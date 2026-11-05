// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// TypeSafe's JavaScript SDK (@typesafe-ai/sdk 0.6.0), unmodified, against a
// llmpalooza decision model: TYPESAFE_BASE_URL=http://HOST:PORT node
// typesafe_sdk_check.mjs MODEL (the SDK resolvable from the working
// directory). The same questions and checks as typesafe_sdk_check.py.
import { choice, noul, score, TypeSafeClient } from "@typesafe-ai/sdk";

const model = process.argv[2];
process.env.TYPESAFE_API_KEY ??= "unused";
const client = new TypeSafeClient();
const response = await client.systemOne({
  model,
  state: { document: "I was charged twice for my subscription. Please fix this ASAP." },
  questions: {
    category: choice("What is this ticket about?", { billing: null, technical: null, other: null }),
    urgent: noul("Is this urgent?"),
    anger: score("How upset is the customer?", ["calm", "annoyed", "angry"]),
  },
});
const { category, urgent, anger } = response.answers;
const sum = (m) => Object.values(m).reduce((a, b) => a + b, 0);
if (!["billing", "technical", "other"].includes(category.choice)) throw new Error("choice");
if (Math.abs(sum(category.probabilities) - 1) > 1e-3) throw new Error("choice probabilities");
if (!(urgent.noul >= 0 && urgent.noul <= 1)) throw new Error("noul");
if (!(anger.score >= 0 && anger.score <= 2)) throw new Error("score");
if (Math.abs(sum(anger.probabilities) - 1) > 1e-3) throw new Error("score probabilities");
console.log(JSON.stringify(response));
