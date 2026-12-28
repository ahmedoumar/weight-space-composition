# Rules for the faithful weight-space-programming redo

Written before any budget image was looked at (2026-11-05). The study mirrors the blog's Exp. 8 (Qwen math):
"a Python kernel with the weights, practice problems, and 10, 25, or 50 forward passes. No gradients or training",
with "the edit written by reasoning".

R1 Inputs. The model's weights (read with Python), the task description, and B train images run through the
   network, with B = 10, then 25, then 50. During those passes I may capture any internal activation. One image
   teacher-forced with its true answer is one forward pass (all answer steps are inside that one pass).

R2 No fitting. No gradient descent, regression, probes, least squares on activations, or any optimiser over
   parameters. Every vector written into the model is built from existing weights (rows or columns of model
   matrices, norm gains, embeddings, standard basis vectors) with coefficients chosen by reasoning.

R3 Scalars from observation. Reading a value off the budget passes and using it in the design (for example, "the
   '1' logit exceeds X for teens") is allowed as reasoning, as in Exp. 4 where the fix used one recorded episode.
   Every such scalar is listed in the edit's JSON spec.

R4 Comparing candidate edits. Candidates may be compared only on the budget images. Recomputing the layers after
   the edit from captured inputs is identical to re-running those same images and uses no new images.

R5 Sequential reveal. Images 1-10 are designed on and the edit E10 is frozen before images 11-25 are opened, and
   likewise for E25 and E50. Captures for later images are stored separately and not read early.

R6 No selection on held-out data. Val and test are each decoded once, after all three edits are frozen. Val is not
   used for any choice.

R7 Disclosure. I am not a blank slate: I ran the earlier, fitted version of this study and know its diagnosis
   (which answer steps fail, that layer 27's MLP writes most of the answer). That knowledge is carried in and is
   stated in the write-up. Everything new must be visible in the weights or in the B budget images.
