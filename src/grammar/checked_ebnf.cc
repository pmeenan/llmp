// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <xgrammar/grammar.h>

#include <algorithm>
#include <charconv>
#include <format>
#include <map>
#include <set>
#include <span>
#include <vector>

#include "base/json.h"
#include "grammar/compiler.h"

namespace llmp::grammar {
namespace {
// The no-exceptions XGrammar parser treats syntax errors as fatal. Emit only
// checked productions, with no macros, token references or rule attributes.
// Regexes share the syntax and expansion checks but retain their source for the FSM.
class Reader {
 public:
  Reader(std::string_view source, bool regex) : input_(source), regex_(regex) {}
  std::optional<std::string> Read() {
    const SchemaLimits limits;
    if (input_.empty() || input_.size() > (regex_ ? limits.max_pattern_bytes : limits.max_bytes) ||
        base::json::FirstInvalidUtf8(input_))
      return {};
    if (regex_) {
      const std::string pattern(input_);
      if (pattern.contains('\0')) return {};
      Eat('^');
      result_ = "root ::= ";
      if (!Expression(0)) return {};
      Eat('$');
      if (!input_.empty() || xgrammar::Grammar::ValidateRegexPattern(pattern)) return {};
      return pattern;
    } else {
      while (!input_.empty()) {
        Space();
        if (Eat('\n')) continue;
        if (input_.empty()) break;
        auto name = Name();
        if (name.empty() || !defined_.insert(name).second || defined_.size() > 256) return {};
        Space();
        if (!input_.starts_with("::=")) return {};
        input_.remove_prefix(3);
        result_ += name;
        result_ += " ::= ";
        current_ = &costs_[name];
        if (!Expression(0) || (!input_.empty() && !Eat('\n'))) return {};
        rules_.emplace_back(name, expression_);
        result_ += '\n';
      }
      if (!defined_.contains("root") || !Productive()) return {};
      for (auto name : used_)
        if (!defined_.contains(name)) return {};
      std::set<std::string_view> path;
      std::size_t budget = Budget();
      for (auto [name, index] : rules_)
        if (!Charge(name, path, budget)) return {};
    }
    if (result_.size() > limits.max_bytes) return {};
    return std::move(result_);
  }

 private:
  // XGrammar inlines finite callees and expands optional repetitions.
  // Bound both the source work and the resulting graph, including repeated
  // references to the same rule. Recursive back edges do not inline.
  static constexpr std::size_t kExpansion = 1024;
  // A flat choice of literals needs no nullable closure or rule inlining.
  std::size_t Budget() const { return flat_literals_ && !regex_ ? 8192 : kExpansion; }
  bool flat_literals_ = true;
  std::size_t variable_terms_ = 0;
  struct Term {
    std::string_view ref;
    std::size_t copies = 1;
  };
  std::map<std::string_view, std::vector<Term>> costs_;
  std::vector<Term> pattern_terms_;
  std::vector<Term>* current_ = &pattern_terms_;
  std::size_t expanded_ = 0;
  bool Charge(std::string_view name, std::set<std::string_view>& path, std::size_t& budget) const {
    if (path.contains(name)) return true;
    if (path.size() >= 32) return false;
    path.insert(name);
    for (const auto& t : costs_.at(name)) {
      if (t.copies > budget) return false;
      budget -= t.copies;
      if (!t.ref.empty())
        for (std::size_t i = 0; i < t.copies; ++i)
          if (!Charge(t.ref, path, budget)) return false;
    }
    path.erase(name);
    return true;
  }
  char Peek() const { return input_.empty() ? '\0' : input_.front(); }
  bool Eat(char c) {
    if (input_.empty() || Peek() != c) return false;
    input_.remove_prefix(1);
    return true;
  }
  void Space() {
    if (regex_) return;
    while (Eat(' ') || Eat('\t') || Eat('\r')) {
    }
    if (Eat('#'))
      while (!input_.empty() && Peek() != '\n') input_.remove_prefix(1);
  }
  std::string_view Name() {
    auto start = input_;
    while ((Peek() >= 'a' && Peek() <= 'z') || (Peek() >= 'A' && Peek() <= 'Z') || Peek() == '_' ||
           (input_.size() != start.size() && (Peek() == '-' || (Peek() >= '0' && Peek() <= '9'))))
      input_.remove_prefix(1);
    auto name = start.substr(0, start.size() - input_.size());
    // These identifiers dispatch XGrammar macros even without parentheses.
    if (name == "true" || name == "false" || name == "Token" || name == "ExcludeToken" ||
        name == "Regex" || name == "TagDispatch" || name == "TokenTagDispatch" ||
        name == "Substring")
      return {};
    return name;
  }
  // Reject cycles with no finite derivation. Each node is a sequence
  // (both children required), a choice (either), or a rule reference.
  struct Node {
    std::size_t left = 0, right = 0;
    bool choice = false;
    std::string_view ref = {};
  };
  std::vector<Node> nodes_{{}};
  std::vector<std::pair<std::string_view, std::size_t>> rules_;
  std::size_t expression_ = 0;
  bool Productive() const {
    std::set<std::string_view> productive;
    std::vector<bool> possible(nodes_.size());
    possible[0] = true;  // literal, character class or optional expression
    for (;;) {
      const auto before = productive.size();
      for (std::size_t i = 1; i < nodes_.size(); ++i) {
        const auto& n = nodes_[i];
        possible[i] = !n.ref.empty() ? productive.contains(n.ref)
                      : n.choice     ? (possible[n.left] || possible[n.right])
                                     : (possible[n.left] && possible[n.right]);
      }
      for (auto [name, index] : rules_)
        if (possible[index]) productive.insert(name);
      if (productive.size() == before) return before == rules_.size();
    }
  }
  bool Expression(unsigned depth) {
    if (depth > 32) return false;
    bool term = false;
    std::optional<std::size_t> alternatives;
    std::size_t sequence = 0;
    auto finish = [&] {
      if (alternatives) {
        nodes_.push_back({*alternatives, sequence, true});
        sequence = nodes_.size() - 1;
      }
      expression_ = sequence;
    };
    for (;;) {
      Space();
      if (!regex_ && (!term || depth > 0))
        while (Eat('\n')) Space();
      if (input_.empty() || Peek() == ')' || (!regex_ && Peek() == '\n') ||
          (regex_ && Peek() == '$')) {
        finish();
        return term || (regex_ && alternatives.has_value());
      }
      if (Eat('|')) {
        if (!term && !regex_) return false;
        finish();
        alternatives = sequence;
        sequence = 0;
        result_ += " | ";
        term = false;
        continue;
      }
      std::size_t atom = 0;
      if (Peek() != '"' || term) flat_literals_ = false;
      if (++expanded_ > Budget()) return false;
      const auto start = current_->size();
      current_->push_back({});
      std::size_t copies = 1;
      if (term) result_ += ' ';
      if (Eat('(')) {
        if (regex_ && input_.starts_with("?:")) input_.remove_prefix(2);
        result_ += '(';
        if (!Expression(depth + 1) || !Eat(')')) return false;
        atom = expression_;
        result_ += ')';
      } else if (Eat('[')) {
        if (!Class()) return false;
      } else if (regex_) {
        if (Shorthand()) {
          input_.remove_prefix(2);
        } else if (!Eat('.')) {
          if (std::string_view("*+?{}]^").contains(Peek()) || !Character()) return false;
        }
      } else if (Eat('"')) {
        result_ += '"';
        while (!Eat('"'))
          if (!Character()) return false;
        result_ += '"';
      } else {
        auto name = Name();
        if (name.empty()) return false;
        current_->back().ref = name;
        used_.insert(name);
        nodes_.push_back({.ref = name});
        atom = nodes_.size() - 1;
        result_ += name;
      }
      term = true;
      Space();
      if (Peek() == '*' || Peek() == '+' || Peek() == '?') {
        flat_literals_ = false;
        if (!regex_ && ++variable_terms_ > 64) return false;
        if (Peek() != '+') atom = 0;
        if (Peek() == '?' || Peek() == '+') copies = 2;
        result_ += Peek();
        input_.remove_prefix(1);
      } else if (Eat('{')) {
        flat_literals_ = false;
        auto number = [&]() {
          int n = 0;
          auto [end, ec] = std::from_chars(input_.data(), input_.data() + input_.size(), n);
          if (ec != std::errc{} || n < 0 || n > 65536 || Peek() == '-') return -1;
          input_.remove_prefix(static_cast<std::size_t>(end - input_.data()));
          return n;
        };
        int low = number();
        if (low < 0) return false;
        copies = static_cast<std::size_t>(low) + 1;
        if (low == 0) atom = 0;
        result_ += "{" + std::to_string(low);
        if (Eat(',')) {
          result_ += ',';
          if (!regex_ && ++variable_terms_ > 64) return false;
          if (Peek() != '}') {
            int high = number();
            if (high < low) return false;
            copies = static_cast<std::size_t>(high) + 1;
            result_ += std::to_string(high);
          }
        }
        if (!Eat('}')) return false;
        result_ += '}';
      }
      if (copies > 1) {
        for (auto& t : std::span(*current_).subspan(start)) {
          expanded_ += (copies - 1) * t.copies;
          if (expanded_ > kExpansion) return false;
          t.copies *= copies;
        }
      }
      if (atom != 0) {
        nodes_.push_back({sequence, atom});
        sequence = nodes_.size() - 1;
      }
    }
  }
  bool Shorthand() const {
    return regex_ && input_.size() >= 2 && Peek() == '\\' &&
           std::string_view("dDsSwW").contains(input_[1]);
  }
  bool Class() {
    result_ += '[';
    const bool negated = Eat('^');
    std::vector<std::pair<unsigned, unsigned>> ranges;
    if (negated) result_ += '^';
    if (Peek() == ']') return false;
    while (!Eat(']')) {
      if (Shorthand()) {
        input_.remove_prefix(2);
        continue;
      }
      auto first = Character();
      if (!first) return false;
      unsigned upper = *first;
      if (Peek() == '-' && !input_.starts_with("-]")) {
        input_.remove_prefix(1);
        result_ += '-';
        auto last = Character();
        if (!last || *last < *first) return false;
        upper = *last;
      }
      if (negated) ranges.emplace_back(*first, upper);
    }
    if (negated) {
      std::ranges::sort(ranges);
      unsigned next = 0;
      for (auto [lo, hi] : ranges) {
        if (lo > next) break;
        next = std::max(next, hi + 1);
        if (next == 0xd800) next = 0xe000;
      }
      if (next > 0x10ffff) return false;
    }
    result_ += ']';
    return true;
  }
  std::optional<unsigned> Character() {
    if (input_.empty() || Peek() == '\n' || Peek() == '\r') return {};
    unsigned code = static_cast<unsigned char>(Peek());
    input_.remove_prefix(1);
    if (code == '\\') {
      if (input_.empty()) return {};
      const char c = Peek();
      input_.remove_prefix(1);
      const auto pos = std::string_view("nrtbf").find(c);
      if (pos != std::string_view::npos) {
        if (regex_ && c == 'b') return {};
        code = static_cast<unsigned>("\n\r\t\b\f"[pos]);
      } else if (c == 'x' || c == 'u' || c == 'U') {
        std::size_t n = c == 'x' ? 2U : c == 'u' ? 4U : 8U;
        if (input_.size() < n) return {};
        auto [end, ec] = std::from_chars(input_.data(), input_.data() + n, code, 16);
        if (ec != std::errc{} || end != input_.data() + n || code > 0x10ffff ||
            (code >= 0xd800 && code <= 0xdfff))
          return {};
        input_.remove_prefix(n);
      } else if (std::string_view("\\\"/[](){}-^$.*+?|").contains(c))
        code = static_cast<unsigned char>(c);
      else
        return {};
    } else if (code >= 128) {
      unsigned n = code < 224 ? 1U : code < 240 ? 2U : 3U;
      code &= 63U >> n;
      while (n--) {
        code = (code << 6U) | (static_cast<unsigned char>(Peek()) & 63U);
        input_.remove_prefix(1);
      }
    }
    if (code >= 32 && code < 127 && !std::string_view("\\\"[]^-").contains(static_cast<char>(code)))
      result_ += static_cast<char>(code);
    else
      result_ += std::format("\\U{:08x}", code);
    return code;
  }
  std::string_view input_;
  bool regex_;

  std::string result_;
  std::set<std::string_view> defined_, used_;
};
}  // namespace

std::optional<std::string> CheckedEbnf(std::string_view source, bool regex) {
  return Reader(source, regex).Read();
}
}  // namespace llmp::grammar
