# Test Report

All college details in this project are fictional. Greenfield Institute of Technology is a demonstration dataset, not a real institution.

Settings: top-k = 3, similarity threshold = 0.3.

| # | Type | Question | Expected | Actual Result | Top score (record id, category) | Records used | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Factual | What courses are offered? | Courses | Greenfield Institute of Technology offers two‑year Master of Technology programs in Computer Science and in Embedded Systems, alongside its B.Tech undergradu... | 0.4258 (3, Courses) | 3, 6, 4 | PASS |
| 2 | Factual | What is the admission process? | Admissions | Applicants submit the Greenfield Institute of Technology admission form online through the institute’s admissions portal. | 0.5298 (8, Admissions) | 8, 32, 7 | PASS |
| 3 | Factual | What is the eligibility for B.Tech? | Eligibility, Admissions, or Courses | To be eligible for B.Tech at Greenfield Institute of Technology, a candidate must:  - Be at least 17 years old on 1 July of the admission year, and   - Have ... | 0.6827 (15, Eligibility) | 15, 14, 13 | PASS |
| 4 | Factual | Does the college provide hostel facilities? | Hostel | Yes, the college provides hostel facilities. | 0.5650 (39, Hostel) | 39, 40, 36 | PASS |
| 5 | Factual | What is the placement support? | Placements | Placement support is the assistance provided by the placement cell, which is located on the first floor of Block C. Students go to that office for campus pla... | 0.5115 (24, Placements) | 24, 25 | PASS |
| 6 | Factual | Is there a library on campus? | Library | Yes, the campus has a central library. | 0.4255 (44, Library) | 44, 41, 56 | PASS |
| 7 | Factual | Does the college offer any scholarships? | Scholarships | Yes. Greenfield Institute of Technology offers scholarships, with applications open from July until 31 August, and also provides need‑based grants of up to R... | 0.4882 (32, Scholarships) | 32, 30, 31 | PASS |
| 8 | Paraphrased | Which academic programs can students study? | Courses | I could not find this information in the provided dataset. | 0.3679 (6, Courses) | 6, 30, 61 | FAIL |
| 9 | Paraphrased | Does the institution help students find jobs? | Placements | Yes. Greenfield Institute of Technology assists students in finding jobs by organizing campus placements, where students can register for interviews with vis... | 0.3667 (29, Placements) | 29, 25 | PASS |
| 10 | Paraphrased | How do I get admitted to the college? | Admissions or Eligibility | Submit the Greenfield Institute of Technology admission form online through the institute’s admissions portal. | 0.4140 (8, Admissions) | 8, 12, 50 | PASS |
| 11 | Out-of-dataset | What is the weather today? | Exact fallback message | I could not find this information in the provided dataset. | 0.0791 (4, Courses) | 0 | PASS |
| 12 | Out-of-dataset | Who won the cricket match yesterday? | Exact fallback message | I could not find this information in the provided dataset. | 0.1477 (51, Laboratories) | 0 | PASS |
| 13 | Out-of-dataset | What is the hostel fee? | Exact fallback message | I could not find this information in the provided dataset. | 0.4032 (39, Hostel) | 39, 19, 18 | PASS |
| 14 | Out-of-dataset | Can international students apply for admission? | Exact fallback message | I could not find this information in the provided dataset. | 0.3402 (8, Admissions) | 8, 29, 32 | PASS |
| 15 | Out-of-dataset | Are there scholarships for international students? | Exact fallback message | I could not find this information in the provided dataset. | 0.4691 (31, Scholarships) | 31, 32, 21 | PASS |
| 16 | Out-of-dataset | How much is the bus fee? | Exact fallback message | I could not find this information in the provided dataset. | 0.3374 (19, Fees) | 19, 10, 18 | PASS |
| 17 | Out-of-dataset | What is the examination fee? | Exact fallback message | I could not find this information in the provided dataset. | 0.4534 (19, Fees) | 19, 10, 18 | PASS |

16 of 17 passed
