# Working on Organizer

These instructions apply to people and AI agents. The source is [Organizer](https://github.com/bloodf/orca_organizer) by Heitor Ramon Ribeiro (bloodf) and contributors.

## Reuse and credit

- Read [LICENSE](LICENSE) (GPL-3.0-or-later) before reusing code. Preserve the original authors, third-party notices and licenses for the material you use.
- When distributing copies, keep the required copyright, license and warranty notices. Mark modified versions with prominent notices of the changes and their dates. Meet the GPL requirements for licensing and supplying corresponding source when distributing binaries.
- Never present copied or adapted material as independently written. Renaming, translating, porting, refactoring or using an AI tool does not erase the origin. Check generated output for reused code, artwork and documentation before publishing.
- For a derivative, identify the original project and your changes in the README or credits. Suggested wording is “Based on [Organizer](https://github.com/bloodf/orca_organizer) by bloodf”. Credit other authors whose work you used. Do not imply endorsement.
- For an independent implementation inspired by the project, please use “Inspired by [Organizer](https://github.com/bloodf/orca_organizer) by bloodf”. This acknowledgment is voluntary.

These guidelines add no license conditions. A credit line alone does not satisfy the license.

## Verification

Test the affected behavior before publishing. Keep credentials, private printer addresses and personal files out of fixtures, logs and screenshots. Use simulated devices unless the operator explicitly authorizes a real printer test.

Always pass `--use-mock-keychain --password-store=basic` to headless Chrome, including launches through Playwright or Puppeteer.
