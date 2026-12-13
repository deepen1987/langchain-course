# Concepts.md rules
- Concepts.md is my personal glossary. Add to it; don't remove or reword
  existing entries unless I ask. Corrections: tell me first.
- Keep the numbering, and update Contents and anchor links with new sections.
- Keep entries short: a definition, then bullets.
- Verify fast-moving facts (libraries, models) and link the source.
- Diagrams live in `static/diagrams/`. Edit the `.mmd`, then regenerate the PNG
  from that folder:
  ```bash
  mmdc -i name.mmd -o name.png -c theme.json -b white -s 2 -w 1400
  ```
