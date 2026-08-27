# Tutor commands — cheat sheet

Type `/` in Claude Code to see this list live. Or type `/modes` to have me print it.

| Command | When to use it | What I do |
|---|---|---|
| `/teach <topic>` | First exposure to new material | Explain the idea, then minimal implementation line by line — you predict the next line before I reveal it |
| `/stuck <thing>` | After **20 min** of real effort | I ask what you've tried, then give ONE hint. No solutions |
| `/review [file]` | You finished writing something | Critique: correctness, PyTorch idioms, bugs, what an interviewer would flag. I do NOT rewrite it |
| `/quiz [topic]` | End of Block A or Block B | 5 questions, one at a time, graded as you go |
| `/solve <thing>` | Escape hatch only | Full solution + logged in `notes/solve-log.md` + you rebuild it from scratch tomorrow |

Extra (not tutor modes, but useful):
- `/handoff` — end-of-session summary so tomorrow starts where you left off
- `/code-review` — deeper review pass on a diff or branch

## The daily shape

```
Block A  Build      2h45m   /teach → you write it → /review
Block B  Theory     45m     read docs → /quiz
Block C  LeetCode   45m     2 problems, 25-min cap each
Commit   10m                message = what you can now DO, not what you read
```

## Guardrails (from the plan)

- **20-minute rule.** Real effort = you printed shapes, read the error, formed a hypothesis. Then `/stuck`.
- **Predict before running.** Output shapes, loss after step 1, whether a change helps. Being wrong is the point.
- **`/solve` gets logged and rebuilt next day.** More than 2 per week = slow down.
- **Rebuild days (5, 12, 19) are non-negotiable.**
- If a day runs over: cut Block B before Block A. Never cut LeetCode entirely — 20 min minimum.
