![Jarvis Digital Twin](assets/banner.svg)

# Jarvis Digital Twin

A personal AI assistant experiment: a digital-twin style system with a
React and Vite frontend, automation through n8n, architecture docs and a
test suite in the repo.

![Architecture](assets/architecture.svg)

## Stack

Python backend, React and Vite frontend, n8n automation,
`docs/architecture.md`.

## Run it

Copy `.env.example` to `.env` with your own n8n credentials, then follow
the architecture doc for the services. Real credentials belong in your
local `.env` only.

## Privacy first

A system like this is only useful if its owner can see what it remembers.
[THREAT-MODEL.md](THREAT-MODEL.md) sets out the boundaries: what stays
local, what an automation may touch, and why memory needs an audit page.

## Honest limits

Personal system, shaped around my own workflows. Parts assume local services
and my data. It is not a turnkey assistant for someone else yet.

## Next idea

A memory-inspection page: see exactly what the twin remembers, where it
came from, and delete it. Personal AI only works if the memory is auditable.
