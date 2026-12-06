// The team's paper. Build it with `bin/build-paper` (README.md, "The paper"; paperkit/README.md).
// One sentence per line, so two people's edits to one paragraph merge cleanly: the build warns of
// a line that holds two sentences, or of a sentence wrapped across lines.
#import "build/paperkit.typ": *
#show: paper.with(
  title: [Inferring Teachers from Student Weights and Outputs],
  authors: ((name: [Team 01], affiliation: [Model Genealogy Hackathon 2026]),),
  abstract: [
    #todo[Write the abstract.]
  ],
)

= Introduction <sec-introduction>
#todo[Say what the challenge asks and what we found.]

= Methods <sec-methods>
#todo[Describe each method, starting from WRITEUP.md and EXPERIMENTS.md.]

= Results <sec-results>
#todo[Report each number through the ledger (a data source in paper/data/), never typed by hand.]

= Limitations <sec-limitations>
#todo[Say what the results don't show.]
