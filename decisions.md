# Decisions and interview notes (plain English)

Each entry: what we chose, why, what it costs, and a one-line answer you can say out loud.

## The big idea
A chatbot that only knows what is in your Confluence. Instead of asking the AI to remember everything, we first **look up** the few pages that matter, then hand them to the AI and say "answer from these". That is RAG (retrieval-augmented generation). Most of the quality comes from the lookup step, not the AI.
> Say: "RAG is search first, then answer. If the search is bad, the answer is bad, so I measure the search separately."

## Where the data comes from
**Live Confluence API, not a file export.** Real data, and it lets us re-sync only pages that changed. Cost: needs an API token, and it depends on the network.
> Say: "I sync by page version number, so a re-run only downloads pages someone edited."

**Detect deleted pages.** If a page is deleted in Confluence but stays in our index, the bot quotes a page that no longer exists. Each sync compares against the full page list and removes what is gone.

**Not done yet: page permissions.** Right now everything the token can see is indexed. Fine for you alone, unsafe for a team, because someone could read a page they are not allowed to see through the bot. Fix: store who can see each page and filter search results by the asker.
> Say: "The biggest real-world gap in RAG is permissions. I would filter before search, not after."

## Cleaning the pages (parse)
**Turn Confluence's internal format into plain text with headings.** The raw format is full of tags and macros the AI cannot use. We keep headings, tables, lists and code, and drop things like the auto table of contents.
Why keep headings: each piece of text later remembers "Page > Section > Subsection", which tells the search where it came from.
> Say: "Garbage in, garbage out. Cleaning comes before anything clever."

## Cutting into pieces (chunking, next stage)
**Split by headings first, then by size (about 400 words worth, with a little overlap).** The AI and the search work on small pieces, not whole pages. Too big and the piece is vague. Too small and it loses context. Overlap stops an answer being cut in half at a boundary. We start with 400 and test other sizes against our question set, not guess.
> Say: "I picked chunk size by measurement. Here are the scores for three sizes."

## Turning text into numbers (embeddings)
**Local model (`bge-small`), not a paid service.** An embedding turns a piece of text into a list of numbers so that similar meanings sit close together. A local model is free, private, and works offline. Cost: slightly weaker than the biggest hosted models. Small size means fast and cheap on a laptop.
> Say: "Embeddings let search match meaning, so 'reset password' finds 'change your login credentials'."

## Where the pieces are stored (pgvector)
**Postgres with the pgvector add-on, not a separate vector database.** One database holds the numbers, the text, the page info, and keyword search. Fewer moving parts to run and learn, and Postgres is what most companies already use. Cost: a specialist vector database may be faster at very large scale, which we do not need yet.
> Say: "I chose the boring option that does the job. I would revisit at tens of millions of pieces."

## Finding the right pieces (retrieve)
**Use two searches and merge them (hybrid).** Meaning-search is good at "same idea, different words". Keyword search is good at exact things like error codes and product names. Each misses what the other catches. We combine the two ranked lists into one.
**Then re-sort the best 30 with a more careful model (reranker).** The first search is fast but rough. The reranker reads the question and each piece together, which is slower but more accurate, so we only use it on a short list.
**Test each part on and off.** Keep a part only if the score goes up.
> Say: "I added hybrid search because vector search alone missed exact identifiers. Here is the before and after."

## Writing the answer (llm, answer)
**Answers must cite the page link, and the bot says "I don't know" when the search results are weak.** A confident wrong answer is worse than no answer. Citations let a person check.
**AI calls go through one small wrapper service (running through local Claude Code), not scattered around the code.** One place to change the model, test it, and control cost.
> Say: "I made refusing to answer a feature, and I measure how often it hallucinates."

## Proving it works (evals)
**A list of 30 to 50 real questions with the right page for each.** This is the scoreboard.
- *recall@5*: how often the right page appears in the top 5 results. This tells us if search works.
- *MRR*: how high up the right page is. Higher is better.
- Answer quality (does it stick to the sources, is it correct) is judged separately, by an AI judge, less often.
Why split them: if answers are bad, we need to know whether search failed or the writing failed.
> Say: "Every change I made moved a number. No number, no change."

## How the code is organised
**One folder per stage (`services/ingest`, `parse`, ...), talking only through small written formats (`contracts/`).** Each stage can be tested and replaced alone, and a change in one cannot silently break another. If a format changes, it gets a new version and both sides are updated together.
**Tests use fake network calls.** Fast, never flaky, and never depend on Confluence being up.
**Small repeated bits (loading a format file, checking data against it) stay copied for now.** Sharing them would tie the stages together. When more than two stages need it, it moves into one small helper.
**Few files on purpose.** `CLAUDE.md` (rules for the assistant), `plan.md` (status and next steps), this file (the why), one README per stage.

## Words you will be asked about
- **Chunk**: a small piece of a page.
- **Embedding**: a piece of text turned into numbers that capture meaning.
- **Vector search**: find pieces whose numbers are closest to the question's numbers.
- **Hybrid search**: meaning search plus keyword search, merged.
- **Reranker**: a slower, more careful second pass on the top results.
- **Hallucination**: the AI states something that is not in the sources.
- **Grounding**: forcing the answer to come from the retrieved pages.

## Questions to practise
- Why this chunk size, and how do you know? (Show the score table in `plan.md` Results.)
- When does meaning-search fail and keyword search win?
- How do you know if a bad answer is a search problem or a writing problem?
- How does the index stay correct when pages are edited or deleted?
- How do you stop people seeing pages they should not?
- What would break with 100 times more pages?
