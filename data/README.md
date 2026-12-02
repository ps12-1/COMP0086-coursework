Course data files used by the scripts:

- `binarydigits.txt` (Questions 1–3): 100 binary images of 8 × 8 pixels.
- `ssm_spins.txt`, `ssm_spins_test.txt` (Question 4): training and test sequences of the LGSSM.
- `symbols.txt`, `message.txt` (Question 5): the 53 symbols and the encrypted message.
- `warandpeace.txt` (Question 5): the Project Gutenberg text of *War and Peace* (public domain), used to learn the transition statistics.
- `toyexample.data`, `nips.data`, `nips.vocab` (Question 6): from the course LDA bundle. The supplied `nips.vocab` was corrupted;
  the identical course-bundle copy found in three public repositories of former students (sootlasten/lda,
  amitp-ai/UCL_ML_Assignment, AugustOvQ/Collections_UCL-Gatsby-2017) is used. Each of these repositories also contains a
  `nips.data` and `toyexample.data` byte-identical to the course files; `nips.vocab` has 12,419 lines, equal to the largest
  word index in `nips.data`.
