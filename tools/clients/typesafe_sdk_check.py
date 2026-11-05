#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""TypeSafe's Python SDK, unmodified, against a llmpalooza decision model.

Pointed at the server by TYPESAFE_BASE_URL (the SDK's own setting) with a
placeholder key; asks noul, choice and score questions through the SDK's
own builders and checks the typed answers it parses (each probability map
sums to one, the choice is a criteria key, the score within its levels).
Prints the SDK's answers as JSON. Usage (typesafe-sdk==0.7.2 installed):

  TYPESAFE_BASE_URL=http://HOST:PORT typesafe_sdk_check.py MODEL
"""
import json
import math
import os
import sys

import typesafe_sdk as ts


def main() -> int:
    model = sys.argv[1]
    os.environ.setdefault("TYPESAFE_API_KEY", "unused")
    client = ts.TypeSafeClient()
    response = client.system_one(
        model=model,
        state={"document": "I was charged twice for my subscription. Please fix this ASAP."},
        questions={
            "category": {"type": "choice", "instructions": "What is this ticket about?",
                         "criteria": {"billing": None, "technical": None, "other": None}},
            "urgent": {"type": "noul", "instructions": "Is this urgent?"},
            "anger": {"type": "score", "instructions": "How upset is the customer?",
                      "criteria": ["calm", "annoyed", "angry"]},
        },
    )
    answers = response.answers
    category, urgent, anger = answers["category"], answers["urgent"], answers["anger"]
    assert category.choice in ("billing", "technical", "other"), category
    assert math.isclose(sum(category.probabilities.values()), 1.0, abs_tol=1e-3)
    assert 0.0 <= urgent.noul <= 1.0
    # The SDK parses score levels as integers.
    assert 0.0 <= anger.score <= 2.0 and set(anger.legend) == {0, 1, 2}
    assert math.isclose(sum(anger.probabilities.values()), 1.0, abs_tol=1e-3)
    assert response.usage.input_tokens > 0
    print(json.dumps(response.model_dump(mode="json"), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
