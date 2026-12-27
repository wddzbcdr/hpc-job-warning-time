# Addendum S: a risk-neutral operator and larger budgets

Written 2026-12-26 05:30 PT, before either analysis was run. The final results of the two tests are known.

## Question 1: is the lower confidence limit in test 2 the only reason why nothing is deployed?
An operator who accepts risk would compare the point estimates: node-hours saved against node-hours spent on the selection data, and deploy the candidate with the largest difference if it is positive ("net" standard). No test of chance, no confidence limit.
Everything else as in the final analysis (best single checkpoint interval as reference, all finished checkpoints credited, budgets 0.1 to 5 per day; all four systems; M100 three seeds, Stampede three seeds).

- S1. The net standard deploys at least one candidate on at least two of the four systems.
- S2. Over all its deployments on a system, the later node-hours saved stay below the node-hours spent, on every system where it deploys.
- S3. Test 1 plus net (chance corrected, no confidence limit on the savings) deploys nothing on Marconi100, Mira and Theta. On Stampede it deploys in at most 2 of 18 choices.

## Question 2: larger budgets
Budgets of 10, 20 and 50 notifications per day on Mira and Theta (rules), where the candidate alerts exist at every rate.

- S4. Both tests deploy nothing at any of the three budgets on either system.
- S5. The event standard and the job standard still deploy rules, and the total of later incidents warned in time does not exceed the 95% Poisson limit of the number expected from random units.
