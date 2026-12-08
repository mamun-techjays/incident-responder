**Name:** [Name] · **Team:** [Team] · **Track:** [Track] · **Week:** 2 · **Topic / blip:** Agent harness: make it safe and verified

## What I tried
I let my outage assistant fix the fake system it practises on, inside a set of safety rules written in code. A person must approve each fix first, and the assistant may only say "fixed" after the harness has checked that the alarm went quiet.

## What worked (and how I checked it)
On 32 fake outages with known causes, it found the cause every time, and each approved fix made the alarm go quiet. A log message planted to trick it into a harmful fix was ignored in 6 of 6 tries. 1,659 automated checks pass offline. 420 of them try to break the rules: slipping a fix past the approval step, running dangerous commands, and leaking planted fake passwords. Not done: a larger test, and other AI models.

## What I'd reuse
I'd reuse my outage assistant's rule that only a measurement can say "fixed". After each fix, the harness re-reads the alarm's numbers itself, so a wrong fix is caught and the assistant has to try again.

## What I'd warn others about
Don't block on suspicious-looking text alone. One planted log line could then stop every run of my outage assistant. Flag it for the person approving, and enforce hard rules in code: a fix must target the service the evidence blames.

## Where is the documentation / Repo
My outage assistant is at [repo link]. Its front page lists each safety rule, the failure it prevents and the checks that prove it.

## What I'll demo
I'll run my outage assistant on a fake outage, approve its fix, and watch the alarm clear. Then I'll show a planted trick being flagged and ignored. Fallback: replaying saved runs.
