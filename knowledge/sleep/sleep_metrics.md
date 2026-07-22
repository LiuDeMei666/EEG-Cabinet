# Sleep-domain knowledge

Sleep stages are Wake, N1, N2, N3, and REM in 30-second epochs. Total Sleep Time is the sum of all non-Wake epochs.
Sleep Efficiency is Total Sleep Time divided by annotated recording time. Sleep Onset Latency is the interval from the start
of the scored record to the first non-Wake epoch. Wake After Sleep Onset is Wake time between the first and last sleep epoch.

This MVP detects candidate N3 slow waves after 0.5-2 Hz filtering when trough-to-subsequent-positive-peak amplitude is at
least 75 microvolts. This transparent rule is an approximation, not the unpublished BrainAgent detector.

