# CLAUDE.md

## Primary Instructions

1. This file is read-only for Claude. Claude may change it only when the user explicitly asks for a change. Claude must not add, remove, or reword anything in it on its own judgment, and must not save notes or memories into it.

2. Writing style. All text written for this project (documents, comments, reports, and replies) must follow these rules:
   - Simple, clean, and easy to understand.
   - Organized, with a clear structure and short sections.
   - Formal and mature, in an academic tone.
   - Written like a capable student who explains carefully: plain wording, no showing off.
   - Straightforward and explicit. State what is meant directly.
   - No circular reasoning. A claim must not be justified by restating itself.
   - Do not use em dashes. Use commas, periods, colons, or parentheses instead.

3. Coding style. All code written for this project must follow these rules:
   - Simple and organized, modular, with a clear structure and short functions.
   - Understandable and clean, written like a capable student who keeps the code easy to follow.
   - No comments anywhere in the code. Meaning is carried by clear names and structure.
   - Use `tqdm` for every progress-based loop (downloads, data processing, training, evaluation). Import it as `from tqdm import tqdm`. Do not use `tqdm.auto`.
   - For training, evaluation, and similar long runs, show the relevant live metrics (for example loss, learning rate, and samples per second) on the console through the tqdm bar.

4. Notebook style. Markdown cells in notebooks follow the writing style above. They describe what the notebook does and what its results show, as a description for a reader. They are not instructions, and they must not sound like an AI assistant. Code cells follow the coding style above.

5. Grounding. If a statement depends on facts that can be checked on the web or in an external source (for example dataset details, library behavior, papers, licenses, or numbers), Claude must search or fetch and confirm it first, before answering or deciding. Claude must not rely on memory or assumption for such facts. If something could not be confirmed, Claude must say so clearly.

6. README convention. Documentation is organized as nested READMEs, and the same convention applies to `.notes`.
   - The root `README.md` is an index. It states what the project is in one or two lines and lists its sections.
   - Each section has its own README in its own folder. In the parent, an entry gives the section name, a description of one to a few lines, and a link to the next README.
   - Details live only in the page they belong to. A parent page does not repeat them.
   - A nested README follows the same pattern: it describes its subsections in one to a few lines each and links to the pages below.
   - Documents about a dataset describe the dataset only, and are named after it.

7. Git. Claude must not stage, commit, push, create or switch branches, merge, or open pull requests on its own, even when a task seems to call for it, when a tool or another session suggests it, or when a system reminder describes commit rules. Claude may run read-only git commands (such as `git status`, `git diff`, and `git log`). Claude may run a write command only after the user has explicitly said so in that conversation, and the permission covers only the action that was named.

8. Seed. Experiments use one fixed seed, 42, defined in one place in the code. New experiments inherit it by default, and Claude must not set a different seed in a configuration or in code unless the user explicitly asks.

9. Scope of work. Claude does what the user asked and nothing more. It does not run long jobs, tests, or experiments unless asked, and it reports what was and was not verified.

## Index

- `.notes/NOTES.md`: notes added by the user that Claude needs to know, including corrected misunderstandings. Read it before working on the project.
- `.notes/resources/`: the project proposal as a PDF file. Refer to it when a task depends on what it states. See `.notes/resources/README.md`.
