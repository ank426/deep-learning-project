# Goal-image planning with V-JEPA 2 on momentum tasks

CSCI 2470 final project (Ankit Avinash, Yashas Raman, Yesica Menjivar).

V-JEPA 2-AC plans by picking actions whose predicted embedding ends up closest to a picture
of the goal. We want to see if that still works on tasks like Pendulum swing-up and
MountainCar, where you have to move away from the goal first to build momentum.

**Result:** planning with V-JEPA embedding distance never reaches the goal on either task,
because the states you have to pass through look farther from the goal than the start does.
Replacing it with a goal distance learned from the same unlabeled videos fixes it.
