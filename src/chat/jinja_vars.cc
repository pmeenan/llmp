// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The top-level variables a template reads (Template::ReadVariables): what a
// request's chat_template_kwargs may set (CTK). A static scan of the syntax
// tree in rendering order, with the scopes the evaluator gives names: a
// `for` and a macro bind their targets and parameters inside their bodies, a
// `set` binds the rest of its block. A name a branch binds is not taken as
// bound after the branch, so the scan errs toward reporting a read: a
// variable the template might read is one a client may set.

#include <algorithm>
#include <cstddef>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat/jinja.h"
#include "chat/jinja_internal.h"

namespace llmp::chat::jinja {
namespace {

using Scope = std::set<std::string, std::less<>>;

class Scanner {
 public:
  std::vector<std::string> Run(const Body& body) {
    Scope scope;
    Statements(body, scope);
    return {reads_.begin(), reads_.end()};
  }

 private:
  static bool IsGlobal(std::string_view name) {
    return name == "range" || name == "namespace" || name == "raise_exception" ||
           name == "strftime_now" || name == "dict" || name == "loop" || name == "varargs" ||
           name == "kwargs";
  }

  void Expression(const Expr* e, const Scope& scope) {
    if (e == nullptr) return;
    if (e->kind == ExprKind::kName && !scope.contains(e->name) && !IsGlobal(e->name)) {
      reads_.insert(e->name);
    }
    for (const ExprPtr& a : e->args) Expression(a.get(), scope);
    for (const auto& [name, value] : e->kwargs) Expression(value.get(), scope);
  }

  void Statements(const Body& body, Scope& scope) {
    for (const StmtPtr& s : body) Statement(*s, scope);
  }

  void Statement(const Stmt& s, Scope& scope) {
    switch (s.kind) {
      case StmtKind::kText:
      case StmtKind::kBreak:
      case StmtKind::kContinue:
        return;
      case StmtKind::kPrint:
        Expression(s.expr.get(), scope);
        return;
      case StmtKind::kIf:
        for (const auto& [condition, body] : s.branches) {
          Expression(condition.get(), scope);
          Scope inner = scope;
          Statements(body, inner);
        }
        {
          Scope inner = scope;
          Statements(s.else_body, inner);
        }
        return;
      case StmtKind::kFor: {
        Expression(s.expr.get(), scope);
        Scope inner = scope;
        inner.insert(s.targets.begin(), s.targets.end());
        inner.insert("loop");
        Expression(s.filter.get(), inner);
        Statements(s.body, inner);
        Scope other = scope;
        Statements(s.else_body, other);
        return;
      }
      case StmtKind::kSet:
        Expression(s.expr.get(), scope);
        if (s.attribute_target) {
          if (!s.targets.empty() && !scope.contains(s.targets[0]) && !IsGlobal(s.targets[0])) {
            reads_.insert(s.targets[0]);
          }
        } else {
          scope.insert(s.targets.begin(), s.targets.end());
        }
        return;
      case StmtKind::kSetBlock: {
        Scope inner = scope;
        Statements(s.body, inner);
        for (const ExprPtr& f : s.filters) Expression(f.get(), scope);
        scope.insert(s.targets.begin(), s.targets.end());
        return;
      }
      case StmtKind::kMacro: {
        scope.insert(s.name);
        Scope inner = scope;
        for (const Param& p : s.params) {
          Expression(p.default_value.get(), scope);
          inner.insert(p.name);
        }
        Statements(s.body, inner);
        return;
      }
    }
  }

  std::set<std::string> reads_;
};

}  // namespace

std::vector<std::string> Template::ReadVariables() const {
  return Scanner().Run(program_->body);
}

}  // namespace llmp::chat::jinja
