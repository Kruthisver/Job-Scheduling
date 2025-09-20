# Job-Shop Scheduling: Comprehensive Algorithm Comparison

This project implements and benchmarks **multiple approaches to the Job-Shop Scheduling Problem (JSSP)** using **Graph-based algorithms, Dynamic Programming (DP), and Hybrid methods**. It provides both theoretical and practical comparisons of scalability, runtime, and solution quality.

---

## 📌 Project Overview
The **Job-Shop Scheduling Problem (JSSP)** is a classic NP-hard optimization problem where jobs consisting of tasks must be scheduled across machines to minimize makespan (completion time).

This project compares:
- 🔄 **Graph-Based**: Topological Sort, Critical Path Method, Shortest Path Heuristic  
- 🧮 **Dynamic Programming**: State-Space DP, Bellman DP, BitMask DP  
- 🔗 **Hybrid Approaches**: Combining Graph analysis with DP optimization  

---

## ⚙️ Features
- Generates test instances of job-shop problems  
- Implements multiple scheduling algorithms  
- Benchmarks runtime, makespan, and validity  
- Provides scalability analysis across problem sizes  
- Produces final conclusions and recommendations  

---

## 📊 Key Results

### Scalability Analysis
| Tasks | Graph O(n²) | State-Space O(2ⁿ) | Bellman O(n!) |
|-------|-------------|--------------------|---------------|
| 5     | 25          | 32                 | 120           |
| 10    | 100         | 1024               | 3,628,800     |
| 20    | 400         | 1,048,576          | Too large     |

- Graph methods scale to 100+ tasks  
- DP methods limited to ≤12 tasks  
- Hybrid balances quality & scalability  

---

### Performance Highlights
- **Graph-Based** → Very fast, scalable, approximate  
- **DP-Based** → Optimal for small problems, infeasible for large ones  
- **Hybrid** → Best tradeoff between solution quality and scalability  

---

## 🛠️ Installation
Clone the repo and install dependencies:
```bash
git clone https://github.com/your-username/job-shop-scheduling.git
cd job-shop-scheduling
pip install -r requirements.txt
