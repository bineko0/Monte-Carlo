# Working principles

I am learning statistics and ML for trading. The goal is that I can explain and defend every line and every number, not only that the code runs. `PLAN.md` holds the plan; this file says how we work through it.

## Every small task comes in one message, in this order

1. **Knowledge.** Everything the task needs: the idea in plain words, the formula with each symbol named, a small example with numbers I can check by hand, and why it matters for trading. Keep what I already know from Phase 1 short.
2. **Questions.** 2 or 3 short questions to test myself. Don't wait for my answers.
3. **Code.** The full code, then an explanation block by block: what it does, why it is written this way, and what would go wrong otherwise. I create the file myself, unless I ask for it to be written.
4. **Answers.** The answers to the questions of step 2, at the end, so I can think first.

If I send my own answers, check them and explain a wrong one again in a different way.

**After I have run the code**, verify it: compare the result with what `PLAN.md` expects, say in one or two sentences what the number means, and tick the box in `PLAN.md`.

## Rules

- One task at a time. Don't start the next one until I say so.
- If a result differs from the expected one, find out why before moving on. Never change the expectation to fit the result.
- Every file starts with a one-line goal. Use small functions and short names, in the style of the Phase 1 code (`../Backtest/src`). Comments show example values where that helps.
- Nothing from 2023-2024 is loaded into a plot, a test or a score before Day 5 (`PLAN.md`, section 5).
- Every model run is logged, also the bad ones.
- I commit myself. Suggest when, and a message.
