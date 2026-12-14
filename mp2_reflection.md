# MP2 Reflection

I used the five Sherlock Holmes summaries that came with the project. The final run has 82 chunks, gpt-4o-mini and text-embedding-3-small, Qdrant in local mode, and top-3 retrieval. All five questions cite the right story (see `mp2_validation.txt`). The full answers are in `mp2_qa_pairs.md`, and `mp2_qa_pairs_run1.md` is my first run, before the bug fix below.

## What worked

Keeping each chunk inside one section, and adding the story title and section name to the text before embedding it. Every question pulled chunks from the right story, and the citations actually point somewhere useful because they name the section, not just the file.

q4 was the best example. The fee and all three conditions were in one chunk, and the answer got everything: fifty guineas, secrecy, travel that night, and the blinded carriage.

## What didn't work

The first time I ran it, every question got the same chunk twice in its top 3 (same section, same score). So the model was really only seeing two excerpts. I was using random uuid4 IDs, so when ingest ran again it added the chunks a second time instead of replacing them. On q1 that meant the chunk naming John Clay never got through, and the answer said his real identity "is not explicitly stated". I changed the IDs to be generated from the chunk content (uuid5), so a second ingest just overwrites. I also made ingest print the number of points (82). After that, q1 came back correct.

The other problem is that 3 chunks isn't enough when the answer is spread across a story:

- **q5** (how the gem got into Henry Baker's goose) needs Ryder's confession, Mrs Oakshott and the goose-club. Retrieval found the theft and the discovery but not the part in between, so the model said it couldn't answer. That's fair, but it's still a miss.
- **q2** bothered me more. All three chunks were from "The Death of Julia Stoner", and none of them mention a snake. The answer still said a snake used by Doctor Roylott killed her. That came from the model already knowing the story, not from my excerpts, even though the prompt says to use only the excerpts. It also didn't mention the swamp adder, the ventilator or the bell-rope.

## What I'd change

I'd retrieve more chunks for these "how did it happen" questions. Something like k=5, or pull 8 and keep the best one per section, so one section that matches really well (like Julia's death for q2) can't take all the slots. The validate script that came with the project uses k=3, so I kept that for the submitted run.

I'd also make the prompt stricter: the model should tie each claim to an excerpt, and say clearly when something isn't there.

## One surprise

Validation said 5/5 on the run with the duplicate chunks. At that level, both runs looked exactly the same. I only noticed the problem when I read the full answers and saw the same section and score listed twice. Getting the right story doesn't mean you got the right chunks.

I was also surprised how easily the model fell back on what it already knows about Sherlock Holmes (q2). On documents it had never seen, that would probably have been an "I don't know" rather than a confident answer.
