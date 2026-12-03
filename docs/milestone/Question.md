## The course project

The project is where you'll put all of this into practice. In groups of 3-4, you'll take a data science problem from a loose idea to a working, tested and documented piece of software, built with whatever AI tools you have access to (or none).

It's worth 35% of your grade, and runs alongside the lectures for the rest of the quarter.

It's up to you what you work on. It could be:

- **research based**: something you need for your own research, for example a pipeline to clean and combine data from your lab's instruments
- **class based**: an analysis from another course, taken further and built properly
- **a hobby project**: for example, analysing your own running or cycling data, or a tool that tracks surf conditions from NOAA buoy data

It should be meaty enough to be useful: real data (ideally more than fits comfortably in a spreadsheet), more than one processing step, and a clear answer to "who would use this, and for what?"

---

### What's involved

Each milestone uses what we'll have covered in the lectures by then:

| Milestone                  | Due            | What                                                                                                       |
| -------------------------- | -------------- | ---------------------------------------------------------------------------------------------------------- |
| M1 - Proposal              | Fri Oct 16     | Your group, your idea and your data (next slide)                                                           |
| M2 - Design                | Mon Nov 16     | A spec, the architecture, how each step scales (measured, not guessed), a test plan and a working skeleton |
| M3 - Final                 | Sun Nov 29     | The repository (code, tests and CI), a log of how you used AI tools, and a short report                    |
| Presentation and interview | Nov 30 - Dec 4 | A short presentation in class, and a 10 minute interview with your group where everyone answers questions  |

You can use any coding assistant or agent you like, or none. What we grade is your judgement: whether you can show the result is correct, explain why it's built the way it is, and say when it's done. "The agent wrote it" won't get you very far in the interview!

---

### M1 Project Proposal - Template

The purpose of this proposal is to describe the data science problem your group wants to address, the intended user, the data you will use, and what “done” will mean for your project. Your idea may be refined after receiving feedback.

#### Group

- Student names:
- Contact person:
- Proposed project title:

#### Problem and Intended User

What problem do you want to solve? Who would use the project, and for what purpose?

#### Data

Please describe what data you will use, where it comes from, approximately how large it is, whether you have access to it, and any licensing, privacy, or sensitivity concerns.

#### Definition of “Done”

List 3–5 specific things the finished project should be able to do. These should be concrete enough to test or demonstrate.

#### Questions or Concerns

Describe anything the instructor should know, such as sensitive or restricted data, overlap with research or another course, technical risks, uncertainty about scope, or help your group needs.

> Submission Checklist

> The group has 3–4 students.
> The proposal identifies a problem and intended user.
> The data source, approximate size, and access status are described.
> The proposal includes 3–5 concrete definitions of “done.”
> Relevant privacy, licensing, or research concerns are disclosed.
> One proposal will be submitted per group on Gradescope.

---

## Project Update Due Monday 11/23 - M2

**Total:** 100 pts | **Submission Format:** Submit as one PDF and a ZIP attachment of code or GitHub link shared with gshippee (or public).

### 1. Spec Rubric (70 pts)

_Maximum 4 pages; if you require more, please provide justification._

#### General Clarity and Readability (6 pts)

Please read over your spec before submitting and ensure everything makes sense and is clearly understood by you and your teammates. If you can't understand it being familiar with the project, I probably won't be able to.

#### Introduction (8 pts)

- **Background & Goal (2 pts):** Provide a background for your project, what you're trying to achieve, why, and at a high level how.
- **In Scope (2 pts):** What is in scope?
- **Out of Scope (2 pts):** What is out of scope / what are the boundaries of the project?
- **Work Distribution (2 pts):** How is the project work being distributed across the group?

#### Requirements (18 pts)

Graded holistically across characteristics of a good requirement: Correct, Unambiguous, Complete, Consistent, Ranked for importance and/or stability, Verifiable, Modifiable, Traceable.

- **References:** [CS ODU Requirements Guide | IEEE 830 Specification](https://www.cs.odu.edu/~zeil/cs350/latest/Public/reqts/index.html)
- **Functional Requirements (9 pts):** Minimum 3 (if more than 3, select which you would like to be graded).
- **Non-Functional Requirements (9 pts):** Minimum 3 (if more than 3, select which you would like to be graded).

#### Data Models (6 pts)

- **Description (2 pts):** Description of what the data is.
- **Schema and Storage (4 pts):** What is the format of the data (columns, rows, description of each), and how are you storing/managing it?
- **Assumptions & Constraints (2 pts):** Assumptions/constraints on the data.

#### System Architecture Diagrams (12 pts)

Pick a minimum of 3 types of diagrams from [Creately UML Diagram Types & Examples](https://creately.com/blog/diagrams/uml-diagram-types-examples/) (for user flows, data flows, infrastructure for analysis, etc.). 4 pts per diagram breakdown:

- **Diagram itself:** 2 pts
- **Description of diagram:** 1 pt
- **Why pick this type of diagram:** 1 pt

#### Test Cases (18 pts)

Will grade that test cases have pre- and post-conditions defined, expected results, and inputs/steps clearly defined. References: [GFG Test Case Creation | GFG Unit vs Functional Tests](https://www.geeksforgeeks.org/software-testing/test-case/)

- **Unit Test Cases (9 pts):** Minimum 3 (if more than 3, select which you would like to be graded).
- **Functional Test Cases (9 pts):** Minimum 3 (if more than 3, select which you would like to be graded).

---

### 2. Code Check-in (30 pts)

_Project code is not required to be complete nor fully working._

- **Code Submission (10 pts):** Attached as ZIP or provide GitHub link with permissions shared to gshippee. Just looking for reasonable progress on the code.
- **Code Description / Check-In (20 pts):**
  - **Reflection (10 pts):** 1-2 paragraphs reflecting on your experience with developing the code so far and any challenges, learnings, or things you expected to be more difficult. This reflection response should not be AI-generated.
  - **Progress Check against Spec (10 pts):** Indicate which requirements are met, which are still in progress, which test cases are passing/failing, and if after developing the code there is anything you might have done differently on the spec side.
