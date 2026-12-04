**Name:** [Name] · **Team:** [Team] · **Track:** [Track] · **Week:** 1 · **Topic / blip:** Agentic frameworks: stand up the agent

## What I tried
I built an AI assistant that finds the cause of computer outages, citing data for each claim. It practises on a simulator (a fake system) and runs on LangGraph, a toolkit for multi-step AI.

## What worked (and how I checked it)
On 9 fake outages with known causes, kept aside while I adjusted it, my assistant found the right cause every time. 620 automated checks pass offline, confirming a fake outage always plays out the same way and that planted fake passwords never reach the AI. Not done: applying fixes, a larger test, or other AI models.

## What I'd reuse
I'd reuse my outage assistant's practice system with built-in answers, so a program grades the AI. A rule-following stand-in for the AI makes those checks free and repeatable.

## What I'd warn others about
Define an AI's answer choices, don't just name them. My outage assistant described a slow database correctly but filed it as a "bad settings change"; definitions took it from 3 of 7 right to 8 of 8 on the same tests.

## Where is the documentation / Repo
My outage assistant is at [repo link]. Its front page shows how to run it and repeat my checks.

## What I'll demo
I'll run my outage assistant live on a fake slow database, showing each step and its evidence. Fallback: replaying a saved earlier run, step by step.
