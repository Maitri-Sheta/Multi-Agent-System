# Five-minute joint demo

**Opening question:** If two files have the same name and average, how do we know the chart belongs to the right file?

## Before sharing the screen

1. Follow the [setup instructions](../README.md#run-locally). Use one machine to drive the app. Both presenters should have the same revision.
2. From the repository's `examples` directory, locate [A/salaries.csv](../examples/A/salaries.csv), [B/salaries.csv](../examples/B/salaries.csv), and [products.csv](../examples/products.csv). All three are synthetic.
3. Open two sessions on the same server. In a private window, upload the products file, choose **price → Mean → Offline replay**, run it, and confirm **1,250**. Leave this result open.
4. In the main window, upload file A, select **salary → Mean → Offline replay**, and run once to warm the model. Select **Clear results**. Share only the app window. Keep keys, terminals and unrelated downloads off screen.

Offline replay uses scripted model decisions. Say this up front. The CrewAI flow, FAISS retrieval, calculations and report checks still run. For a live demonstration, choose **Live Groq** on the synthetic sample and allow extra time for provider responses. Label any fallback you see.

## Speaking order

### 0:00–0:40 · Deep · Set up the question

> Our CSV has four employees and three recorded salaries. If we counted the blank as zero, we would get 150. We expect 200. Let's follow that number from the upload to the report.

Point out the missing salary and the absence of `employee_id` from the measurement choices. Select **Run analysis**.

### 0:40–1:40 · Deep · Follow the decisions

Expand **Replay trace** and **Profile passed to the next stages**. Show the chart selection.

> The profiler requests evidence and then selects an issue. That's why four agents make five scripted calls on this sample. The chart agent chooses axes from aliases. Python checks those choices before plotting the three complete pairs.

Hand off to Maitri with the question “Which guidance did the statistical agent use?”

### 1:40–2:40 · Maitri · Trace the citation

Expand **Retrieved guidance** and **Verified finding passed to reporting**. Show the same finding ID in the report. Open **View Markdown source** and select **Download Markdown**.

> MiniLM embeds a question about the method. FAISS searches curated statistical notes. Here the selected note is mean-01. Python averages 100, 200 and 300. The report editor can choose wording, but the dashboard checks the numbers and source before allowing export.

### 2:40–3:45 · Maitri · Replace the upload

Use **Add files** to replace A with B. Pause before rerunning to show that the prior report and download control disappeared. Run again and compare the chart.

| Check | File A | File B |
| --- | --- | --- |
| Salary at year 1 | 100 | 150 |
| Salary at year 2 | 200 | 200 |
| Salary at year 3 | 300 | 250 |
| Recorded salaries | 3 | 3 |
| Mean | 200 | 200 |

> We found a bug during integration. A profile and a mean could match even when the rows differed. We now check the run ID and a fingerprint of the rows and evidence. The chart changes even though the mean stays the same.

Hand back to Deep by asking “What happens to a different session?”

### 3:45–4:30 · Deep · Check the other session

Clear the salary results. Switch the shared view to the private products window. Point out **price**, **1,250**, four observations and the independent run ID.

> Replacing or clearing one upload leaves the second session intact. The shared knowledge index only contains method guidance. This is a local demo with session isolation.

### 4:30–5:00 · Both · Close with evidence

**Deep:** “We also ran the synthetic salary example with live Groq. It returned a validated chart and report, with a mean of 200 across three observations.”

**Maitri:** “The main checks are reproducible. We can trace a finding back to its inputs, reject an invalid comparison, and block a report that no longer matches its run.”

## If asked for another example

- **Statistical comparison.** Use A, select **One-sample t-test**, and enter a benchmark of **100**. Expect three observations, *t* ≈ 1.73205 and two-sided *p* ≈ 0.225403. This small example demonstrates the calculation. It does not establish that the true mean is 100.
- **Missing retrieval.** If no reference is available, show the explanation. Rebuild the extended index before claiming a successful retrieval.
- **Groq unavailable.** Switch to **Offline replay** and run again. State which mode produced the screen. Keep any earlier live test clearly separate.
