/*!
 *  Copyright (c) 2024 by Contributors
 * \file xgrammar/regex_converter.cc
 */
#include "regex_converter.h"

#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fsm_builder.h"
#include "grammar_parser.h"
#include "support/encoding.h"
#include "support/logging.h"
#include "support/utils.h"

namespace xgrammar {

/*! \brief The class body matched by \s. The regex dialect is ECMAScript, where \s is WhiteSpace
 * (TAB, VT, FF, ZWNBSP and every Space_Separator code point) plus LineTerminator (LF, CR, LS, PS).
 * Unlike \d and \w, it is not ASCII-only. */
constexpr const char* kWhitespaceClassBody =
    R"(\f\n\r\t\v\u0020\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff)";

/*! \brief The complement of kWhitespaceClassBody over the whole codepoint range, for \S. */
constexpr const char* kNonWhitespaceClassBody =
    R"(\x00-\x08\x0E-\x1F\x21-\x9F\xA1-\u167f\u1681-\u1fff\u200b-\u2027\u202a-\u202e)"
    R"(\u2030-\u205e\u2060-\u2fff\u3001-\ufefe\uff00-\U0010FFFF)";

/*!
 * \brief Convert a regex to EBNF.
 * \details The implementation refers to the regex described in
 * https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Regular_expressions
 */
class RegexConverter {
 public:
  explicit RegexConverter(const std::string& regex, bool ecmascript_dot = false)
      : ecmascript_dot_(ecmascript_dot) {
    if (!regex.empty()) {
      // ParseUTF8 takes a C string and stops at the first NUL, so a regex
      // containing one would either yield an empty codepoint vector (leading
      // NUL -- an out-of-bounds read below) or be silently truncated to the
      // prefix. A NUL is never meaningful in a regex, so reject it here.
      if (regex.find('\0') != std::string::npos) {
        XGRAMMAR_LOG(FATAL) << "The regex must not contain null characters.";
        XGRAMMAR_UNREACHABLE();
      }
      regex_codepoints_ = ParseUTF8(regex.c_str(), false);
      if (regex_codepoints_[0] == kInvalidUTF8) {
        XGRAMMAR_LOG(FATAL) << "The regex is not a valid UTF-8 string.";
        XGRAMMAR_UNREACHABLE();
      }
    }
    regex_codepoints_.push_back(0);  // Add a null terminator
  }
  std::string Convert();

 private:
  /**
   * \brief Add a segment string to the result EBNF string. It especially adds a space if needed
   * and add_space is true.
   */
  void AddEBNFSegment(const std::string& element);

  [[noreturn]] void RaiseError(const std::string& message);
  void RaiseWarning(const std::string& message);

  std::string HandleCharacterClass();
  std::string HandleRepetitionRange();
  std::string HandleCharEscape();
  std::string HandleEscape();
  std::string HandleEscapeInCharClass();
  /**
   * \brief Handle group modifier. The general format is "(?" + modifier + content + ")". E.g.
   * "(?:abc)" is a non-capturing group.
   */
  void HandleGroupModifier();

  bool ecmascript_dot_;
  std::vector<TCodepoint> regex_codepoints_;
  TCodepoint* start_;
  TCodepoint* current_;
  TCodepoint* end_;
  std::string result_ebnf_;
  int parenthesis_level_ = 0;
};

void RegexConverter::AddEBNFSegment(const std::string& element) {
  if (!result_ebnf_.empty()) {
    result_ebnf_ += ' ';
  }
  result_ebnf_ += element;
}

void RegexConverter::RaiseError(const std::string& message) {
  XGRAMMAR_LOG(FATAL) << "Regex parsing error at position " << current_ - start_ + 1 << ": "
                      << message;
  XGRAMMAR_UNREACHABLE();
}

void RegexConverter::RaiseWarning(const std::string& message) {
  XGRAMMAR_LOG(WARNING) << "Regex parsing warning at position " << current_ - start_ + 1 << ": "
                        << message;
}

std::string RegexConverter::HandleCharacterClass() {
  std::string char_class = "[";
  ++current_;
  if (*current_ == ']') {
    RaiseError("Empty character class is not allowed in regex.");
  }
  while (*current_ != ']' && current_ != end_) {
    if (*current_ == '\\') {
      char_class += HandleEscapeInCharClass();
    } else {
      char_class += CharToUTF8(*current_);
      ++current_;
    }
  }
  if (current_ == end_) {
    RaiseError("Unclosed '['");
  }
  char_class += ']';
  ++current_;
  return char_class;
}

// {x}: Match exactly x occurrences of the preceding regular expression.
// {x,}
// {x,y}
std::string RegexConverter::HandleRepetitionRange() {
  std::string result = "{";
  ++current_;
  if (!isdigit(*current_)) {
    RaiseError("Invalid repetition count.");
  }
  while (isdigit(*current_)) {
    result += static_cast<char>(*current_);
    ++current_;
  }
  if (*current_ != ',' && *current_ != '}') {
    RaiseError("Invalid repetition count.");
  }
  result += static_cast<char>(*current_);
  ++current_;
  if (current_[-1] == '}') {
    // Matches {x}
    return result;
  }
  if (!isdigit(*current_) && *current_ != '}') {
    RaiseError("Invalid repetition count.");
  }
  while (isdigit(*current_)) {
    result += static_cast<char>(*current_);
    ++current_;
  }
  if (*current_ != '}') {
    RaiseError("Invalid repetition count.");
  }
  result += '}';
  ++current_;
  return result;
}

std::string RegexConverter::HandleCharEscape() {
  // clang-format off
  static const std::unordered_map<char, TCodepoint> CUSTOM_ESCAPE_MAP = {
      {'^', '^'}, {'$', '$'}, {'.', '.'}, {'*', '*'}, {'+', '+'}, {'?', '?'}, {'\\', '\\'},
      {'(', '('}, {')', ')'}, {'[', '['}, {']', ']'}, {'{', '{'}, {'}', '}'}, {'|', '|'},
      {'/', '/'}, {'-', '-'}
  };
  // clang-format on
  if (end_ - current_ < 2 || (current_[1] == 'u' && end_ - current_ < 5) ||
      (current_[1] == 'x' && end_ - current_ < 4) || (current_[1] == 'c' && end_ - current_ < 3)) {
    RaiseError("Escape sequence is not finished.");
  }
  auto [codepoint, len] = ParseNextEscaped(current_, CUSTOM_ESCAPE_MAP);
  if (codepoint != CharHandlingError::kInvalidEscape) {
    current_ += len;
    return EscapeString(codepoint);
  } else if (current_[1] == 'u' && current_[2] == '{') {
    current_ += 3;
    int len = 0;
    TCodepoint value = 0;
    while (HexCharToInt(current_[len]) != -1 && len <= 6) {
      value = value * 16 + HexCharToInt(current_[len]);
      ++len;
    }
    if (len == 0 || len > 6 || current_[len] != '}') {
      RaiseError("Invalid Unicode escape sequence.");
    }
    current_ += len + 1;
    return EscapeString(value);
  } else if (current_[1] == 'c') {
    current_ += 2;
    if (!std::isalpha(*current_)) {
      RaiseError("Invalid control character escape sequence.");
    }
    ++current_;
    return EscapeString((*(current_ - 1)) % 32);
  } else {
    RaiseWarning(
        "Escape sequence '\\" + EscapeString(current_[1]) +
        "' is not recognized. The character itself will be matched"
    );
    current_ += 2;
    return EscapeString(current_[-1]);
  }
}

std::string RegexConverter::HandleEscapeInCharClass() {
  if (end_ - current_ < 2) {
    RaiseError("Escape sequence is not finished.");
  }
  if (current_[1] == 'd') {
    current_ += 2;
    return "0-9";
  } else if (current_[1] == 'D') {
    current_ += 2;
    return R"(\x00-\x2F\x3A-\U0010FFFF)";
  } else if (current_[1] == 'w') {
    current_ += 2;
    return "a-zA-Z0-9_";
  } else if (current_[1] == 'W') {
    current_ += 2;
    return R"(\x00-\x2F\x3A-\x40\x5B-\x5E\x60\x7B-\U0010FFFF)";
  } else if (current_[1] == 's') {
    current_ += 2;
    return kWhitespaceClassBody;
  } else if (current_[1] == 'S') {
    current_ += 2;
    return kNonWhitespaceClassBody;
  } else {
    auto res = HandleCharEscape();
    if (res == "]" || res == "-") {
      return "\\" + res;
    } else {
      return res;
    }
  }
}

std::string RegexConverter::HandleEscape() {
  // clang-format off
  static const std::unordered_map<char, TCodepoint> CUSTOM_ESCAPE_MAP = {
      {'^', '^'}, {'$', '$'}, {'.', '.'}, {'*', '*'}, {'+', '+'}, {'?', '?'}, {'\\', '\\'},
      {'(', '('}, {')', ')'}, {'[', '['}, {']', ']'}, {'{', '{'}, {'}', '}'}, {'|', '|'},
      {'/', '/'}
  };
  // clang-format on
  if (end_ - current_ < 2) {
    RaiseError("Escape sequence is not finished.");
  }
  if (current_[1] == 'd') {
    current_ += 2;
    return "[0-9]";
  } else if (current_[1] == 'D') {
    current_ += 2;
    return "[^0-9]";
  } else if (current_[1] == 'w') {
    current_ += 2;
    return "[a-zA-Z0-9_]";
  } else if (current_[1] == 'W') {
    current_ += 2;
    return "[^a-zA-Z0-9_]";
  } else if (current_[1] == 's') {
    current_ += 2;
    return std::string("[") + kWhitespaceClassBody + "]";
  } else if (current_[1] == 'S') {
    current_ += 2;
    return std::string("[^") + kWhitespaceClassBody + "]";
  } else if ((current_[1] >= '1' && current_[1] <= '9') || current_[1] == 'k') {
    RaiseError("Backreference is not supported yet.");
  } else if (current_[1] == 'p' || current_[1] == 'P') {
    RaiseError("Unicode character class escape sequence is not supported yet.");
  } else if (current_[1] == 'b' || current_[1] == 'B') {
    RaiseError("Word boundary is not supported yet.");
  } else {
    return "\"" + HandleCharEscape() + "\"";
  }
}

void RegexConverter::HandleGroupModifier() {
  if (current_ == end_) {
    RaiseError("Group modifier is not finished.");
  }
  if (*current_ == ':') {
    // Non-capturing group.
    ++current_;
  } else if (*current_ == '=' || *current_ == '!') {
    // Positive or negative lookahead.
    RaiseError("Lookahead is not supported yet.");
  } else if (*current_ == '<' && current_ + 1 != end_ &&
             (current_[1] == '=' || current_[1] == '!')) {
    // Positive or negative lookbehind.
    RaiseError("Lookbehind is not supported yet.");
  } else if (*current_ == '<') {
    ++current_;
    while (current_ != end_ && isalpha(*current_)) {
      ++current_;
    }
    if (current_ == end_ || *current_ != '>') {
      RaiseError("Invalid named capturing group.");
    }
    // Just ignore the named of the group.
    ++current_;
  } else {
    // Group modifier flag.
    RaiseError("Group modifier flag is not supported yet.");
  }
}

std::string RegexConverter::Convert() {
  start_ = regex_codepoints_.data();
  current_ = start_;
  end_ = start_ + regex_codepoints_.size() - 1;
  bool is_empty = true;
  while (current_ != end_) {
    if (*current_ == '^') {
      if (current_ != start_) {
        RaiseWarning(
            "'^' should be at the start of the regex, but found in the middle. It is ignored."
        );
      }
      ++current_;
    } else if (*current_ == '$') {
      if (current_ != end_ - 1) {
        RaiseWarning(
            "'$' should be at the end of the regex, but found in the middle. It is ignored."
        );
      }
      ++current_;
    } else if (*current_ == '[') {
      is_empty = false;
      AddEBNFSegment(HandleCharacterClass());
    } else if (*current_ == '(') {
      is_empty = false;
      ++current_;
      ++parenthesis_level_;
      AddEBNFSegment("(");
      if (current_ != end_ && *current_ == '?') {
        ++current_;
        HandleGroupModifier();
      }
    } else if (*current_ == ')') {
      is_empty = false;
      if (parenthesis_level_ == 0) {
        RaiseError("Unmatched ')'");
      }
      // Empty alternative before ')' (e.g. "(a|)" or "(a|$)"): emit "" so it isn't a bare '|'.
      if (!result_ebnf_.empty() && result_ebnf_.back() == '|') {
        AddEBNFSegment("\"\"");
      }
      --parenthesis_level_;
      AddEBNFSegment(")");
      ++current_;
    } else if (*current_ == '*' || *current_ == '+' || *current_ == '?') {
      is_empty = false;
      result_ebnf_ += static_cast<char>(*current_);
      ++current_;
      if (current_ != end_ && *current_ == '?') {
        // Ignore the non-greedy modifier because our grammar handles all repetition numbers
        // non-deterministically.
        ++current_;
      }
      if (current_ != end_ &&
          (*current_ == '{' || *current_ == '*' || *current_ == '+' || *current_ == '?')) {
        RaiseError("Two consecutive repetition modifiers are not allowed.");
      }
    } else if (*current_ == '{') {
      is_empty = false;
      result_ebnf_ += HandleRepetitionRange();
      if (current_ != end_ && *current_ == '?') {
        // Still ignore the non-greedy modifier.
        ++current_;
      }
      if (current_ != end_ &&
          (*current_ == '{' || *current_ == '*' || *current_ == '+' || *current_ == '?')) {
        RaiseError("Two consecutive repetition modifiers are not allowed.");
      }
    } else if (*current_ == '|') {
      is_empty = false;
      // Empty alternative before '|': emit "" so there's no bare '|' on the left.
      // Covers leading ("^$|abc"), consecutive ("a||b") and group-start ("(|a)") cases.
      if (result_ebnf_.empty() || result_ebnf_.back() == '|' || result_ebnf_.back() == '(') {
        AddEBNFSegment("\"\"");
      }
      AddEBNFSegment("|");
      ++current_;
    } else if (*current_ == '\\') {
      is_empty = false;
      AddEBNFSegment(HandleEscape());
    } else if (*current_ == '.') {
      is_empty = false;
      AddEBNFSegment(ecmascript_dot_ ? R"([^\n\r\u2028\u2029])" : R"([\u0000-\U0010FFFF])");
      ++current_;
    } else {
      is_empty = false;
      // Non-special characters are matched literally.
      AddEBNFSegment("\"" + EscapeString(*current_) + "\"");
      ++current_;
    }
  }
  if (parenthesis_level_ != 0) {
    RaiseError("The parenthesis is not closed.");
  }
  // Trailing empty alternative, e.g. "abc|": emit "" so it doesn't end with a bare '|'.
  if (!result_ebnf_.empty() && result_ebnf_.back() == '|') {
    AddEBNFSegment("\"\"");
  }
  if (is_empty) {
    AddEBNFSegment("\"\"");
  }
  return result_ebnf_;
}

std::string RegexToEBNF(const std::string& regex, bool with_rule_name) {
  RegexConverter converter(regex);
  if (with_rule_name) {
    return "root ::= " + converter.Convert() + "\n";
  } else {
    return converter.Convert();
  }
}

bool CanSearchRawSchemaPattern(const std::string& pattern, int min_length, int max_length) {
  return max_length == -1 && (min_length == 0 || (min_length == 1 && pattern == R"(\S)"));
}

namespace {

struct SearchBranch {
  std::string_view body;
  bool anchored_start;
  bool anchored_end;
};

// An unquantified group covering an entire alternative preserves its boundaries. Peel it
// and inherit outer anchors without distributing arbitrary concatenations or quantifiers.
bool CollectSearchBranches(
    std::string_view pattern,
    bool anchored_start,
    bool anchored_end,
    size_t nesting,
    std::vector<SearchBranch>* branches
) {
  // Bound the repeated scans of deeply nested anchored patterns.
  if (nesting == 64) {
    return false;
  }
  size_t depth = 0;
  bool in_class = false;
  size_t begin = 0;
  size_t last_anchor = std::string_view::npos;
  size_t first_group_end = std::string_view::npos;
  bool nested_anchor = false;
  bool leading_anchor = false;
  for (size_t i = 0; i <= pattern.size(); ++i) {
    if (i == pattern.size() || (!in_class && depth == 0 && pattern[i] == '|')) {
      if (in_class || depth != 0) {
        return false;
      }
      bool trailing_anchor = last_anchor != std::string_view::npos && last_anchor + 1 == i;
      if (last_anchor != std::string_view::npos && !trailing_anchor) {
        return false;
      }
      auto body =
          pattern.substr(begin + leading_anchor, i - begin - leading_anchor - trailing_anchor);
      bool start = anchored_start || leading_anchor;
      bool end = anchored_end || trailing_anchor;
      if (!nested_anchor) {
        branches->push_back({body, start, end});
      } else {
        if (body.empty() || body.front() != '(' || first_group_end != i - trailing_anchor - 1) {
          return false;
        }
        size_t content = 1;
        if (body.substr(0, 3) == "(?:") {
          content = 3;
        } else if (body.substr(0, 3) == "(?<") {
          size_t name_end = body.find('>', 3);
          if (name_end == std::string_view::npos ||
              body.substr(3, name_end - 3)
                      .find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") !=
                  std::string_view::npos) {
            return false;
          }
          content = name_end + 1;
        } else if (body.size() > 1 && body[1] == '?') {
          return false;
        }
        if (!CollectSearchBranches(
                body.substr(content, body.size() - content - 1), start, end, nesting + 1, branches
            )) {
          return false;
        }
      }
      begin = i + 1;
      last_anchor = first_group_end = std::string_view::npos;
      nested_anchor = leading_anchor = false;
      continue;
    }
    char c = pattern[i];
    if (c == '\\') {
      if (i + 1 == pattern.size()) {
        return false;
      }
      ++i;
    } else if (in_class) {
      if (c == ']') {
        in_class = false;
      }
    } else if (c == '[') {
      in_class = true;
    } else if (c == '(') {
      ++depth;
    } else if (c == ')') {
      if (depth == 0) {
        return false;
      }
      if (--depth == 0 && first_group_end == std::string_view::npos) {
        first_group_end = i;
      }
    } else if (c == '^') {
      if (depth != 0) {
        nested_anchor = true;
      } else if (i == begin) {
        leading_anchor = true;
      } else {
        return false;
      }
    } else if (c == '$') {
      if (depth != 0) {
        nested_anchor = true;
      } else if (last_anchor == std::string_view::npos) {
        last_anchor = i;
      } else {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

std::string RawSchemaPatternToEBNF(const std::string& pattern) {
  constexpr const char* kAnyString = "[^]*";
  if (pattern.empty() || pattern == R"([\s\S]*)") {
    return kAnyString;
  }
  // Match through the first non-space character without forking a candidate
  // at every position.
  if (pattern == R"(\S)") {
    return std::string("[") + kWhitespaceClassBody + "]* [" + kNonWhitespaceClassBody + "] " +
           kAnyString;
  }

  std::vector<SearchBranch> branches;
  if (!CollectSearchBranches(pattern, false, false, 0, &branches)) {
    // The legacy converter has no assertion nodes for arbitrary internal anchors. Retain
    // its full-match behavior rather than adding search wildcards after dropping assertions.
    return RegexConverter(pattern, /*ecmascript_dot=*/true).Convert();
  }

  std::string result = "(";
  bool accepts_all = false;
  for (const auto& part : branches) {
    if (result.size() != 1) {
      result += " | ";
    }
    if (!part.anchored_start) {
      result += kAnyString;
      result += " ";
    }
    std::string body(part.body);
    result += "(" + RegexConverter(body, /*ecmascript_dot=*/true).Convert() + ")";
    if (!part.anchored_end) {
      result += " ";
      result += kAnyString;
    }
    if (!accepts_all && !(part.anchored_start && part.anchored_end) &&
        (body.empty() || body.find_first_of("|?*{(") != std::string::npos)) {
      // The body has no remaining assertions. A nullable body matches every input even
      // if it is pinned to one boundary; two anchors instead restrict it to empty input.
      // Literal-only expressions and single characters with '+' cannot be nullable.
      auto nullable = RegexFSMBuilder::MatchesEmpty(body);
      accepts_all = !nullable.IsErr() && std::move(nullable).Unwrap();
    }
  }
  result += ")";
  if (accepts_all) {
    // Validate all alternatives before eliding them (e.g. a malformed class in a sibling).
    ParseEBNF("root ::= " + result + "\n");
    return kAnyString;
  }
  return result;
}

}  // namespace xgrammar
