/*!
 *  Copyright (c) 2024 by Contributors
 * \file xgrammar/regex_converter.h
 * \brief Convert a regex string to EBNF grammar string.
 */

#ifndef XGRAMMAR_REGEX_CONVERTER_H_
#define XGRAMMAR_REGEX_CONVERTER_H_

#include <string>

namespace xgrammar {

/*!
 * \brief Convert a regex string to EBNF grammar string.
 */
std::string RegexToEBNF(const std::string& regex, bool with_rule_name = true);

/*!
 * \brief Convert a raw JSON Schema pattern to a substring-matching EBNF expression.
 * Boundary anchors are preserved across alternatives and groups wrapping whole alternatives.
 */
std::string RawSchemaPatternToEBNF(const std::string& pattern);

// A length bound and a regex still lack a general intersection in the raw
// converter. Do not widen those grammars unless the pattern implies the bound.
bool CanSearchRawSchemaPattern(const std::string& pattern, int min_length, int max_length);

}  // namespace xgrammar

#endif  // XGRAMMAR_REGEX_CONVERTER_H_
