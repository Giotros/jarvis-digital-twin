# Threat model and privacy boundaries

A digital twin is useful because it knows personal things. That is exactly
why its boundaries need writing down.

## What needs protecting

- Personal memory: notes, preferences and history the twin collects.
- Credentials for connected services, including n8n. These live in local
  environment configuration, never in the repo.
- Automation reach: an n8n flow that can send messages or change data can
  do real damage if it fires on bad input.

## Boundaries

- Local first. Parts of this system assume local services and my own data,
  and that is a feature until there is a reason to change it.
- Least reach per automation. A flow gets the access its job needs, not
  everything the owner has.
- Human approval for outward actions. Sending, posting or deleting on my
  behalf should ask first, however confident the twin feels.
- Memory must be inspectable. The planned memory page exists so the owner
  can see what is remembered, where it came from, and delete it.

## Limits

This is a personal system shaped around one person's workflows. It is not
hardened for other users, shared hosting or hostile input, and it should
not be presented as if it were.
