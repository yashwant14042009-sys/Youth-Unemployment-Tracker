"""Dataset Collector & Synthetic Data Generator for all Custom AI Models.

Generates dedicated training/testing datasets for each individual feature:
1. data/readiness_dataset.csv       (1,000 samples) -> Job Readiness Neural Net & Ridge
2. data/job_matching_dataset.csv    (800 pairs)     -> AI Job Matcher Ranker
3. data/interview_qa_dataset.csv    (360 Q&A pairs) -> Interview Answer Evaluator NLP AI
4. data/interview_accuracy_dataset.csv (synthetic labels) -> Correct/partial/incorrect answer classifier
5. data/camera_gaze_dataset.csv     (1,200 frames)  -> Camera Gaze & Attention Neural Net
6. data/speech_stt_dataset.npz      (420 audio seq) -> Custom Speech-to-Text Acoustic AI
7. data/tts_lexicon.json            (Phoneme model) -> Custom Text-to-Speech Formant AI
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def gen_readiness_dataset(n: int = 1000) -> None:
    rng = np.random.default_rng(101)
    rows = []
    for i in range(n):
        tech = float(np.clip(rng.uniform(0.15, 1.0), 0, 1))
        ver = float(np.clip(tech * rng.uniform(0.2, 0.95), 0, 1))
        mock = float(np.clip(rng.normal(66, 16), 15, 100))
        soft = float(np.clip(rng.normal(68, 15), 20, 100))
        proj = int(rng.integers(0, 6))
        port = float(np.clip(25 + proj * 11 + rng.normal(12, 10), 10, 100))
        course = float(np.clip(rng.uniform(0.1, 1.0), 0, 1))

        # Non-linear ground-truth readiness formula + realistic noise
        score = (
            25.0 * tech
            + 15.0 * ver
            + 15.0 * (mock / 100.0)
            + 15.0 * (soft / 100.0)
            + 10.0 * min(proj, 3) / 3.0
            + 10.0 * (port / 100.0)
            + 10.0 * course
            + 3.5 * (tech * ver)  # interaction bonus
            + float(rng.normal(0, 1.8))
        )
        score = float(np.clip(round(score, 2), 10.0, 99.0))
        placed = 1 if (score >= 66.0 and rng.random() < 0.88) or (score >= 56.0 and rng.random() < 0.25) else 0
        rows.append([
            round(tech, 3), round(ver, 3), round(mock, 1), round(soft, 1),
            proj, round(port, 1), round(course, 3), score, placed
        ])

    with (DATA_DIR / "readiness_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "tech_skill_ratio", "verified_ratio", "mock_interview_score",
            "soft_skill_score", "projects_count", "portfolio_score",
            "course_progress", "readiness_score", "placed"
        ])
        w.writerows(rows)


def gen_job_matching_dataset(n: int = 800) -> None:
    rng = np.random.default_rng(202)
    rows = []
    for _ in range(n):
        skill_overlap = float(rng.uniform(0.0, 1.0))
        verified_overlap = float(np.clip(skill_overlap * rng.uniform(0.0, 1.0), 0, 1))
        project_rel = float(rng.uniform(0.0, 1.0))
        tfidf_sim = float(np.clip(0.65 * skill_overlap + 0.35 * rng.uniform(0, 1), 0, 1))
        readiness_norm = float(rng.uniform(0.25, 0.98))
        match_score = float(np.clip(
            55.0 * skill_overlap + 15.0 * verified_overlap + 15.0 * tfidf_sim
            + 10.0 * project_rel + 5.0 * readiness_norm + float(rng.normal(0, 2.0)),
            0.0, 100.0
        ))
        good_match = 1 if match_score >= 65.0 else 0
        rows.append([
            round(skill_overlap, 3), round(verified_overlap, 3),
            round(project_rel, 3), round(tfidf_sim, 3),
            round(readiness_norm, 3), round(match_score, 1), good_match
        ])

    with (DATA_DIR / "job_matching_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "skill_overlap", "verified_overlap", "project_relevance",
            "tfidf_similarity", "readiness_norm", "match_score", "good_match"
        ])
        w.writerows(rows)


def gen_interview_qa_dataset() -> None:
    random.seed(303)
    templates = [
        ("What is a REST API?", ["http", "get", "post", "stateless", "resource", "json"],
         [
             ("A REST API uses HTTP methods like GET and POST to manage stateless JSON resources.", 92, "excellent"),
             ("REST APIs communicate over HTTP using GET, POST, PUT, DELETE with stateless JSON payloads.", 96, "excellent"),
             ("It is a web interface that uses HTTP requests to send and receive JSON data.", 70, "good"),
             ("REST is used for connecting frontend and backend.", 42, "needs_depth"),
             ("I am not sure about REST API.", 12, "weak"),
         ]),
        ("Explain the difference between an array and a linked list.", ["memory", "index", "insertion", "contiguous", "pointer"],
         [
             ("An array stores elements in contiguous memory with O(1) index access, while a linked list uses pointers for fast insertion.", 95, "excellent"),
             ("Arrays use contiguous memory and fast indexing; linked lists use node pointers so insertion is easier.", 88, "excellent"),
             ("Array has fixed size and index, linked list uses pointers.", 65, "good"),
             ("Both store lists of data in programming.", 35, "needs_depth"),
             ("I forgot the difference.", 10, "weak"),
         ]),
        ("Explain primary key and foreign key.", ["unique", "table", "reference", "relationship", "null"],
         [
             ("A primary key uniquely identifies each row in a table and cannot be null, while a foreign key references a primary key to build a relationship.", 96, "excellent"),
             ("Primary key is unique and not null in a table; foreign key links tables via reference.", 86, "excellent"),
             ("Primary key is unique ID in a table and foreign key connects two tables.", 68, "good"),
             ("Keys are used in SQL databases.", 34, "needs_depth"),
             ("Don't know.", 10, "weak"),
         ]),
        ("Tell me about yourself.", ["education", "skills", "project", "goal", "interested"],
         [
             ("I am a computer science graduate with skills in Java, SQL, and Python. I built a library project and my goal is to contribute as a software developer.", 93, "excellent"),
             ("My education is in engineering, I have built three projects using Python and SQL, and I am interested in backend roles.", 85, "excellent"),
             ("I am a student learning coding and looking for a job.", 52, "needs_depth"),
             ("My name is Rahul.", 20, "weak"),
         ]),
        ("Why do you want this role?", ["learn", "company", "skills", "contribute", "growth"],
         [
             ("I want to contribute my Python and SQL skills to your company while achieving strong learning and career growth.", 92, "excellent"),
             ("This company matches my skills and offers great growth and learning opportunities.", 80, "excellent"),
             ("I need an internship to learn.", 48, "needs_depth"),
             ("Because I need a job.", 18, "weak"),
         ]),
        ("Describe the logic to reverse a string without a built-in reverse function.", ["loop", "index", "swap", "pointer", "length"],
         [
             ("Use two pointers at start and end index of length minus one, loop inward and swap characters.", 95, "excellent"),
             ("Loop from the last index of string length down to zero and build the reversed string.", 84, "excellent"),
             ("Use a for loop from end to start.", 62, "good"),
             ("Use reverse method.", 22, "weak"),
         ]),
    ]
    rows = []
    # Expand to 360 varied samples with realistic phrasing perturbations
    prefixes = ["", "Well, ", "In my experience, ", "To explain clearly, ", "Basically, "]
    suffixes = ["", " That is how it works.", " I have used this in my projects.", ""]
    for _ in range(12):
        for q, kws, ans_list in templates:
            for ans, sc, label in ans_list:
                txt = random.choice(prefixes) + ans + random.choice(suffixes)
                jittered = max(5, min(100, sc + random.randint(-4, 4)))
                rows.append([q, "|".join(kws), txt.strip(), jittered, label])

    with (DATA_DIR / "interview_qa_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "keywords", "answer", "score", "quality_label"])
        w.writerows(rows)


def gen_interview_accuracy_dataset() -> None:
    """Generate synthetic reference/answer pairs for a 3-class accuracy model."""
    rng = random.Random(606)
    examples = [
        ("rest", "What is a REST API?",
         "A REST API uses HTTP methods to access stateless resources and commonly exchanges JSON data.",
         ["http", "get", "post", "stateless", "resource", "json"],
         ["REST uses HTTP verbs such as GET and POST to work with stateless resources, often sending JSON.",
          "It is an HTTP interface for resources. Requests are stateless and JSON is a common response format.",
          "REST APIs expose resources over HTTP and use methods like GET and POST."],
         ["REST is an API that sends HTTP requests and returns data.",
          "It lets a client request resources from a server."],
         ["REST is a database language that stores rows in tables.",
          "REST uses SMTP to send email and requires a stateful connection."]),
        ("array_list", "Explain the difference between an array and a linked list.",
         "An array stores items contiguously and supports indexed access. A linked list stores nodes connected by pointers, which can make insertion easier.",
         ["array", "contiguous", "index", "linked", "node", "pointer", "insertion"],
         ["Arrays keep elements in contiguous memory for fast index access; linked lists connect nodes with pointers and can insert without shifting items.",
          "An array is contiguous and indexed. A linked list joins nodes by pointers, so insertions can be easier.",
          "Arrays provide direct indexing, while linked lists use node links and pointers."],
         ["An array has indexes. A linked list uses nodes.",
          "They both store collections, but their memory layouts differ."],
         ["A linked list stores every element contiguously and supports direct indexing in constant time.",
          "Arrays use database keys, while linked lists are SQL tables."]),
        ("keys", "Explain primary key and foreign key.",
         "A primary key uniquely identifies a row in its table. A foreign key references a key in another table to represent a relationship.",
         ["primary", "unique", "row", "foreign", "reference", "table", "relationship"],
         ["The primary key is a unique row identifier. A foreign key points to a key in another table and connects the records.",
          "A primary key identifies each record; a foreign key references a record in a related table.",
          "Primary keys identify rows uniquely, while foreign keys link tables through references."],
         ["A primary key identifies a row. A foreign key connects related records.",
          "Keys help identify and relate information in tables."],
         ["A foreign key must be unique and identifies every row in its own table.",
          "A primary key is a password used to log in to a database."]),
        ("reverse", "Describe the logic to reverse a string without a built-in reverse function.",
         "Use two indexes at the ends of the string, swap those characters, and move the indexes inward until they meet.",
         ["index", "swap", "string", "start", "end", "loop"],
         ["Set pointers at the first and last positions, exchange the characters, then move both pointers toward the center in a loop.",
          "A loop can swap the characters at the two ends and keep moving inward.",
          "Walk from the final index to the first and append each character to a new string."],
         ["Read the characters from the end and build a new string.",
          "Use a loop to move through the string backwards."],
         ["Sort the letters alphabetically to reverse the string.",
          "Use a hash table to make the string shorter."]),
        ("recursion", "What is recursion in programming?",
         "Recursion is when a function calls itself on a smaller subproblem and stops at a base case.",
         ["function", "calls", "itself", "smaller", "base", "case"],
         ["A recursive function calls itself with a simpler input and uses a base case to stop.",
          "The function repeats by calling itself until its stopping condition is reached.",
          "Recursion solves a problem by reducing it to smaller versions with a base case."],
         ["A function calls itself to do part of its work.",
          "It repeats a function call until it reaches a stop condition."],
         ["Recursion is when several unrelated programs run at the same time.",
          "It is a database rule that prevents duplicate rows."]),
        ("binary_search", "What is the time complexity of binary search on a sorted list?",
         "Binary search takes O(log n) time because each comparison halves the remaining search range.",
         ["binary", "search", "log", "halves", "sorted", "range"],
         ["It is O(log n): after each comparison, binary search discards half of the sorted range.",
          "The run time grows logarithmically because the search interval is halved each step.",
          "Binary search on sorted data has logarithmic time complexity, O(log n)."],
         ["It repeatedly checks the middle item in a sorted list.",
          "The algorithm removes half of the remaining items each step."],
         ["Binary search is O(n squared) because it compares every pair of values.",
          "It runs in O(1) for any input size because the list is sorted."]),
        ("sql_join", "What does a SQL JOIN do?",
         "A SQL JOIN combines rows from two or more tables using a related column or join condition.",
         ["sql", "join", "combines", "rows", "tables", "related", "condition"],
         ["JOIN combines records from tables when their columns meet the join condition.",
          "It brings related rows together from multiple tables using matching columns.",
          "A query joins two tables by matching values in related fields."],
         ["A join connects information from multiple tables.",
          "It combines related database records."],
         ["JOIN encrypts a database and compresses every table.",
          "It deletes rows that do not match a password."]),
        ("dns", "What does DNS do?",
         "DNS translates human-readable domain names into IP addresses that computers use to locate servers.",
         ["dns", "domain", "name", "ip", "address", "server", "translate"],
         ["DNS looks up a domain name and returns the IP address for its server.",
          "It translates website names into network addresses such as IP addresses.",
          "The Domain Name System maps readable host names to IP addresses."],
         ["DNS helps a browser find the address for a website name.",
          "It maps names to addresses on a network."],
         ["DNS encrypts files before they are sent by email.",
          "DNS is the protocol that styles web pages in a browser."]),
        ("http_https", "What is one important difference between HTTP and HTTPS?",
         "HTTPS protects HTTP traffic using TLS encryption and certificate-based server authentication.",
         ["https", "http", "tls", "encrypt", "certificate", "secure"],
         ["HTTPS adds TLS so the connection is encrypted and the server can be authenticated with a certificate.",
          "HTTP sends web traffic without TLS; HTTPS protects that traffic with encryption.",
          "The S indicates TLS security, which encrypts data between browser and server."],
         ["HTTPS is the more secure form of HTTP.",
          "HTTPS protects data sent between a browser and a site."],
         ["HTTP is encrypted by default, but HTTPS disables encryption.",
          "HTTPS is a database query language and HTTP is a programming language."]),
        ("encapsulation", "What does encapsulation mean in object-oriented programming?",
         "Encapsulation bundles data with related methods and controls access to an object's internal state.",
         ["encapsulation", "data", "methods", "access", "object", "state"],
         ["It keeps data and its methods together while limiting direct access to internal state.",
          "An object hides its internal data and provides methods for controlled access.",
          "Encapsulation packages state and behavior and protects an object's implementation details."],
         ["It puts data and behavior together inside an object.",
          "Objects can hide some internal details from other code."],
         ["Encapsulation means a class inherits every method from its parent.",
          "It is the process of sorting objects by their memory address."]),
        ("stack", "What is the order used by a stack?",
         "A stack uses last-in, first-out order: the most recently added item is removed first.",
         ["stack", "last", "first", "lifo", "added", "removed"],
         ["A stack is LIFO, so the last item pushed is the first one popped.",
          "Items leave a stack in reverse insertion order: last in, first out.",
          "The most recently added stack element is removed before older elements."],
         ["A stack removes its newest item first.",
          "Items come out in the opposite order from insertion."],
         ["A stack always removes the oldest item first, like a queue.",
          "A stack chooses an item at random when removing it."]),
        ("train_speed", "A train 120 metres long passes a pole in 6 seconds. What is its speed in km/h?",
         "The speed is 20 metres per second, which is 72 kilometres per hour.",
         ["120", "6", "20", "72", "km", "hour"],
         ["120 divided by 6 is 20 m/s; multiplying by 3.6 gives 72 km/h.",
          "The train travels at 20 metres per second, or 72 kilometres per hour.",
          "Distance over time is 20 m/s, which converts to 72 km/h."],
         ["The speed is 20 metres per second.",
          "It covers 120 metres in 6 seconds."],
         ["The speed is 12 km/h because 120 divided by 10 is 12.",
          "The answer is 6 km/h because the train takes six seconds."]),
        ("sequence", "What comes next in the sequence 2, 6, 12, 20?",
         "The next number is 30; the sequence multiplies consecutive integers, so the next term is 5 times 6.",
         ["30", "5", "6", "multiply", "sequence"],
         ["The answer is 30 because the differences are 4, 6, 8, then 10.",
          "These terms follow n times n plus 1, so the next term is 5 times 6, or 30.",
          "Add the next even difference, 10, to 20 to get 30."],
         ["The next number is 30.",
          "The gap grows by two, so add ten to twenty."],
         ["The next number is 28 because the difference stays eight.",
          "The next number is 25 because each term is squared."]),
        ("worker_days", "Five workers finish a job in 12 days. How long would 10 workers take at the same rate?",
         "At the same rate, doubling the workers halves the time, so 10 workers take 6 days.",
         ["five", "10", "double", "half", "6", "days", "rate"],
         ["The total work is 60 worker-days; at 10 workers it takes 6 days.",
          "Twice as many workers need half the time, which is 6 days.",
          "At a constant rate, 5 times 12 equals 10 times 6."],
         ["They would take 6 days.",
          "More workers reduce the time if their rate is the same."],
         ["They would take 24 days because there are twice as many workers.",
          "They would still need 12 days because time never changes."]),
    ]
    prefixes = ["", "In short, ", "The key point is that ", "To explain it, "]
    suffixes = ["", " That is the main idea.", " This follows from the definition."]
    rows = []
    for qid, question, reference, keywords, correct, partial, incorrect in examples:
        for label, answers in (("correct", correct), ("partially_correct", partial), ("incorrect", incorrect)):
            for answer in answers:
                for _ in range(4):
                    text = rng.choice(prefixes) + answer + rng.choice(suffixes)
                    rows.append([qid, question, reference, "|".join(keywords), text, label])
    rng.shuffle(rows)
    with (DATA_DIR / "interview_accuracy_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question", "reference_answer", "keywords", "answer", "accuracy_label"])
        w.writerows(rows)


def gen_nlp_training_dataset() -> None:
    """Create a small synthetic career-text corpus for the NLP text pipeline."""
    records = [
        ("resume", "Software Developer", "Built a Java REST API with Spring Boot, SQL, Git, unit tests, and documented endpoints.", "Java|REST APIs|Spring Boot|SQL|Git"),
        ("job", "Software Developer", "Develop backend services using Java and Spring Boot. Design REST APIs, write SQL queries, use Git, and test code.", "Java|Spring Boot|REST APIs|SQL|Git"),
        ("resume", "Software Developer", "Created a web application with Python, Flask, PostgreSQL, Docker, and automated testing.", "Python|Flask|PostgreSQL|Docker"),
        ("job", "Software Developer", "The engineer will build reliable APIs, maintain services, review code, and collaborate with product teams.", "APIs|Python|Java|Docker"),
        ("resume", "Data Analyst", "Analyzed sales data using SQL, Excel, Python, statistics, and Power BI dashboards.", "SQL|Excel|Python|Statistics|Power BI"),
        ("job", "Data Analyst", "Prepare reports and dashboards. Use SQL and Excel to clean datasets, apply statistics, and communicate findings.", "SQL|Excel|Statistics|Power BI"),
        ("resume", "Data Analyst", "Built Python data pipelines and Tableau visualizations to track customer retention and revenue.", "Python|Tableau|Data Visualization"),
        ("job", "Data Analyst", "Candidates should explain data clearly and work with Python, SQL, visualization, and business metrics.", "Python|SQL|Data Visualization"),
        ("resume", "UI/UX Designer", "Designed mobile prototypes in Figma and conducted usability interviews with users.", "Figma|Prototyping|User Research"),
        ("job", "UI/UX Designer", "Create accessible interfaces, prototype flows, run user research, and collaborate with engineering.", "Figma|Prototyping|User Research"),
        ("resume", "Digital Marketer", "Planned SEO content, measured campaign analytics, and managed social media calendars.", "SEO|Content Writing|Analytics|Social Media"),
        ("job", "Digital Marketer", "Write campaign content, improve search rankings, and report channel performance using analytics.", "SEO|Content Writing|Analytics"),
        ("interview_reference", "Communication", "I clarified the project goal, divided the work with my team, and reported progress to stakeholders.", "communication|teamwork|planning"),
        ("interview_answer", "Communication", "I worked with my teammates, agreed on tasks, and kept the project group updated.", "communication|teamwork|planning"),
        ("interview_reference", "Problem Solving", "I reproduced the bug, checked the logs, found the failing change, and tested the fix.", "debugging|logs|testing"),
        ("interview_answer", "Problem Solving", "I checked the error logs, isolated the recent change, and verified the repair with tests.", "debugging|logs|testing"),
        ("course", "Python", "Learn Python programming fundamentals, functions, data structures, and practical exercises.", "Python|Data Structures"),
        ("course", "SQL", "Practice SELECT queries, joins, aggregation, and relational database design with sample tables.", "SQL|Database"),
        ("course", "Career Readiness", "Build a project portfolio, practise clear interview answers, and prepare a structured job search.", "Portfolio|Interview|Communication"),
        ("resume", "Cybersecurity Analyst", "Monitored Linux systems, reviewed network logs, and documented security incidents.", "Linux|Networking|Cybersecurity"),
        ("job", "Cybersecurity Analyst", "Investigate alerts, analyze network traffic, document findings, and support incident response.", "Networking|Cybersecurity|Linux"),
        ("resume", "Business Analyst", "Mapped requirements, interviewed users, wrote SQL checks, and presented process changes.", "Requirement Analysis|SQL|Communication"),
        ("job", "Business Analyst", "Gather requirements, document workflows, analyze data, and communicate decisions to stakeholders.", "Requirement Analysis|Analytics|Communication"),
        ("resume", "Java Developer", "Implemented object-oriented Java modules, wrote unit tests, and reviewed pull requests with Git.", "Java|Git|Testing"),
    ]
    with (DATA_DIR / "nlp_training_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "record_type", "role_or_topic", "text", "skills"])
        for index, row in enumerate(records, start=1):
            writer.writerow([f"nlp_{index:03d}", *row])


def gen_camera_gaze_dataset(n: int = 1200) -> None:
    """Synthetic facial/head-pose geometry dataset for Camera Gaze Neural Network."""
    rng = np.random.default_rng(404)
    rows = []
    for i in range(n):
        if i < n // 2:
            # Class 0: Focused on screen
            face_cx = float(np.clip(rng.normal(0.50, 0.06), 0.32, 0.68))
            face_cy = float(np.clip(rng.normal(0.48, 0.06), 0.30, 0.66))
            face_w = float(np.clip(rng.normal(0.28, 0.04), 0.16, 0.45))
            face_h = float(np.clip(face_w * rng.uniform(1.05, 1.30), 0.18, 0.55))
            yaw_offset = float(np.clip(rng.normal(0.0, 0.05), -0.14, 0.14))
            pitch_offset = float(np.clip(rng.normal(0.0, 0.05), -0.14, 0.14))
            face_present = 1.0
            looking_away = 0
        else:
            # Class 1: Looking away / off-center / left frame
            mode = i % 3
            if mode == 0:
                # Turned head left/right
                sign = -1 if (i % 2 == 0) else 1
                face_cx = float(np.clip(0.5 + sign * rng.uniform(0.22, 0.42), 0.05, 0.95))
                face_cy = float(np.clip(rng.normal(0.48, 0.08), 0.20, 0.80))
                face_w = float(np.clip(rng.normal(0.22, 0.04), 0.12, 0.35))
                face_h = float(face_w * 1.2)
                yaw_offset = float(sign * rng.uniform(0.20, 0.45))
                pitch_offset = float(rng.normal(0.0, 0.08))
                face_present = 1.0
            elif mode == 1:
                # Looking down at phone / notes or up
                sign = -1 if (i % 2 == 0) else 1
                face_cx = float(np.clip(rng.normal(0.50, 0.08), 0.25, 0.75))
                face_cy = float(np.clip(0.50 + sign * rng.uniform(0.22, 0.40), 0.05, 0.95))
                face_w = float(np.clip(rng.normal(0.24, 0.04), 0.14, 0.38))
                face_h = float(face_w * 1.15)
                yaw_offset = float(rng.normal(0.0, 0.08))
                pitch_offset = float(sign * rng.uniform(0.22, 0.45))
                face_present = 1.0
            else:
                # No face detected
                face_cx, face_cy, face_w, face_h = 0.0, 0.0, 0.0, 0.0
                yaw_offset, pitch_offset = 0.5, 0.5
                face_present = 0.0
            looking_away = 1

        rows.append([
            round(face_cx, 4), round(face_cy, 4), round(face_w, 4), round(face_h, 4),
            round(yaw_offset, 4), round(pitch_offset, 4), face_present, looking_away
        ])

    with (DATA_DIR / "camera_gaze_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "face_cx", "face_cy", "face_w", "face_h",
            "yaw_offset", "pitch_offset", "face_present", "looking_away"
        ])
        w.writerows(rows)


def gen_speech_stt_dataset() -> None:
    """Generate synthetic spectral/MFCC-like acoustic feature vectors for Custom STT."""
    rng = np.random.default_rng(505)
    vocab = [
        "java", "python", "sql", "rest", "api", "http", "get", "post", "stateless",
        "json", "array", "linked", "list", "memory", "pointer", "primary", "key",
        "foreign", "table", "unique", "project", "skills", "database", "loop",
        "algorithm", "experience", "team", "internship", "software", "developer"
    ]
    n_mfcc = 16
    X_list = []
    y_list = []
    # Each word has a characteristic spectral signature + speaker pitch/noise variations
    base_sigs = rng.normal(0, 1.0, size=(len(vocab), n_mfcc))
    for idx, word in enumerate(vocab):
        for _ in range(18):  # 30 * 18 = 540 labeled acoustic word samples
            sample = base_sigs[idx] + rng.normal(0, 0.28, size=n_mfcc)
            X_list.append(sample)
            y_list.append(idx)

    np.savez(
        DATA_DIR / "speech_stt_dataset.npz",
        X=np.array(X_list, dtype=np.float32),
        y=np.array(y_list, dtype=np.int32),
        vocab=np.array(vocab),
        base_sigs=base_sigs.astype(np.float32),
    )


def gen_tts_lexicon() -> None:
    """Generate formant frequencies (F1, F2, F3) & prosody parameters for Custom TTS."""
    # Standard acoustic vowel/consonant formant targets (Hz)
    phoneme_formants = {
        "a": {"f1": 730, "f2": 1090, "f3": 2440, "dur": 0.085, "voiced": True},
        "e": {"f1": 530, "f2": 1840, "f3": 2480, "dur": 0.075, "voiced": True},
        "i": {"f1": 270, "f2": 2290, "f3": 3010, "dur": 0.075, "voiced": True},
        "o": {"f1": 570, "f2": 840,  "f3": 2410, "dur": 0.085, "voiced": True},
        "u": {"f1": 300, "f2": 870,  "f3": 2240, "dur": 0.080, "voiced": True},
        "b": {"f1": 200, "f2": 900,  "f3": 2100, "dur": 0.045, "voiced": True},
        "d": {"f1": 220, "f2": 1600, "f3": 2600, "dur": 0.045, "voiced": True},
        "g": {"f1": 210, "f2": 1400, "f3": 2300, "dur": 0.045, "voiced": True},
        "l": {"f1": 360, "f2": 1300, "f3": 2600, "dur": 0.055, "voiced": True},
        "m": {"f1": 280, "f2": 1000, "f3": 2200, "dur": 0.060, "voiced": True},
        "n": {"f1": 280, "f2": 1500, "f3": 2500, "dur": 0.055, "voiced": True},
        "r": {"f1": 420, "f2": 1250, "f3": 1650, "dur": 0.055, "voiced": True},
        "v": {"f1": 250, "f2": 1100, "f3": 2200, "dur": 0.055, "voiced": True},
        "w": {"f1": 310, "f2": 750,  "f3": 2200, "dur": 0.055, "voiced": True},
        "y": {"f1": 290, "f2": 2150, "f3": 2950, "dur": 0.055, "voiced": True},
        "z": {"f1": 260, "f2": 1650, "f3": 2600, "dur": 0.060, "voiced": True},
        "s": {"f1": 320, "f2": 1700, "f3": 2700, "dur": 0.065, "voiced": False},
        "f": {"f1": 300, "f2": 1200, "f3": 2300, "dur": 0.060, "voiced": False},
        "h": {"f1": 500, "f2": 1500, "f3": 2500, "dur": 0.050, "voiced": False},
        "k": {"f1": 260, "f2": 1450, "f3": 2400, "dur": 0.045, "voiced": False},
        "p": {"f1": 240, "f2": 950,  "f3": 2150, "dur": 0.045, "voiced": False},
        "t": {"f1": 250, "f2": 1650, "f3": 2650, "dur": 0.045, "voiced": False},
    }
    with (DATA_DIR / "tts_lexicon.json").open("w", encoding="utf-8") as f:
        json.dump({"sample_rate": 16000, "base_f0": 135.0, "phonemes": phoneme_formants}, f, indent=2)


if __name__ == "__main__":
    if "--interview-accuracy-only" in sys.argv:
        gen_interview_accuracy_dataset()
        print("Synthetic answer-accuracy dataset generated in data/interview_accuracy_dataset.csv")
        raise SystemExit(0)
    if "--nlp-only" in sys.argv:
        gen_nlp_training_dataset()
        print("Synthetic NLP corpus generated in data/nlp_training_dataset.csv")
        raise SystemExit(0)
    gen_readiness_dataset()
    gen_job_matching_dataset()
    gen_interview_qa_dataset()
    gen_interview_accuracy_dataset()
    gen_nlp_training_dataset()
    gen_camera_gaze_dataset()
    gen_speech_stt_dataset()
    gen_tts_lexicon()
    print("All feature datasets generated in data/")
