<!-- Banner -->
<div align="center">
  <img
    width="100%"
    src="https://capsule-render.vercel.app/api?type=waving&height=210&color=0:0A2540,50:0066FF,100:00D4AA&text=Computational%20Intelligence%20for%20Electrical%20Machine%20Design&fontColor=FFFFFF&fontSize=30&fontAlignY=35&desc=Machine%20Learning%20Surrogates%20%7C%20MATLAB-Python%20Integration%20%7C%20NSGA-III&descAlignY=60&descSize=16&animation=fadeIn"
    alt="Computational Intelligence for Electrical Machine Design"
  />
</div>

<div align="center">
  <a href="https://git.io/typing-svg">
    <img
      src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=19&duration=3000&pause=1000&color=00D4AA&center=true&vCenter=true&width=800&lines=Data-Driven+Design+of+IPM+Traction+Motors;SVR+and+Neural-Network+Surrogate+Models;Many-Objective+Optimization+with+NSGA-III;MATLAB+%E2%86%94+Python+Engineering+Workflow"
      alt="Animated project description"
    />
  </a>
</div>

<div align="center">
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/MATLAB-Optimization-0076A8?style=for-the-badge&logo=mathworks&logoColor=white" alt="MATLAB"/>
  <img src="https://img.shields.io/badge/PlatEMO-NSGA--III-2563EB?style=for-the-badge" alt="PlatEMO NSGA-III"/>
  <img src="https://img.shields.io/badge/Motor-IPM-00A98F?style=for-the-badge" alt="Interior Permanent Magnet Motor"/>
  <img src="https://img.shields.io/badge/Politecnico%20di%20Torino-MSc%20Thesis-0A2540?style=for-the-badge" alt="Politecnico di Torino MSc Thesis"/>
</div>

<br/>

# Computational Intelligence for the Design of Electrical Machines in the Automotive Sector

This repository presents the work developed for the MSc thesis:

> **Computational Intelligence for the Design of Electrical Machines in the Automotive Sector**

**Candidate:** Bharath Kanaiah Parthiban  
**Degree:** MSc in Automotive Engineering  
**Institution:** Politecnico di Torino  
**Supervisors:** Maurizio Repetto and Luigi Solimene  
**Academic year:** 2024/2025  

---

## Overview

Designing an electric traction motor is a multidisciplinary optimization problem involving electromagnetic, thermal, and mechanical requirements.

High-fidelity Finite Element Analysis (FEA) can provide accurate performance estimates, but repeatedly evaluating thousands of candidate motor geometries is computationally expensive. This project investigates a data-driven alternative in which machine-learning models approximate the simulation outputs and are then used inside an evolutionary optimization algorithm.

The complete workflow combines:

- A multi-physics dataset of **4,096 Interior Permanent Magnet motor configurations**
- **Support Vector Regression**
- **Artificial Neural Networks**
- Direct **MATLAB–Python integration**
- **NSGA-III** through the PlatEMO framework
- Pareto-front analysis for conflicting motor-design objectives

The primary engineering trade-off is:

- **Maximize electromagnetic torque**
- **Minimize torque ripple**

---

## Research Motivation

Interior Permanent Magnet motors are widely used in electric-vehicle traction applications because they provide:

- High torque density
- High efficiency
- Strong field-weakening capability
- Compact packaging
- Reliable operation across a wide speed range

Their design is nevertheless challenging because a change in one geometric variable can affect electromagnetic performance, mechanical stress, temperature, material usage, and operating constraints.

The proposed surrogate-based workflow reduces the need to run a complete FEA simulation for every candidate evaluated during optimization.

---

## Proposed Workflow

```mermaid
flowchart LR
    A[IPM Design Variables] --> B[SyRe Electromagnetic Simulations]
    B --> C[Mechanical and Thermal Evaluation]
    C --> D[Dataset: 4096 Configurations]
    D --> E[Data Preprocessing in Python]

    E --> F1[SVR Surrogate Models]
    E --> F2[Neural-Network Surrogate Models]

    F1 --> G[MATLAB-Python Interface]
    F2 --> G

    G --> H[PlatEMO NSGA-III]
    H --> I[Pareto-Optimal Motor Designs]
    I --> J[Constraint Checking and FEA Validation]
```

---

## Dataset

The study uses a dataset containing **4,096 IPM motor configurations** generated from the open electromagnetic finite-element code **SyRe**, together with mechanical-stress and temperature evaluation modules.

Each configuration contains eight variable design inputs and seven evaluated performance outputs.

### Input Design Variables

| No. | Design variable | Range |
|---:|---|---:|
| 1 | Barrier position | 0.65–0.85 p.u. |
| 2 | Barrier width | 0.30–0.70 p.u. |
| 3 | Rotor radius | 60–78 mm |
| 4 | Tooth width | 3.8–6.3 mm |
| 5 | Tooth length | 15–22.5 mm |
| 6 | Slot opening | 0.10–0.40 p.u. |
| 7 | Barrier shift | −4–6 mm |
| 8 | Current phase angle | 30–60° |

### Performance Outputs

| No. | Output |
|---:|---|
| 1 | Electromagnetic torque |
| 2 | Torque ripple |
| 3 | Copper mass |
| 4 | Magnet mass |
| 5 | Power factor |
| 6 | Von Mises stress |
| 7 | Winding temperature |

> The optimization problem uses eight decision variables. Other machine quantities may remain fixed during a specific optimization study.

---

## Surrogate Models

Two machine-learning approaches are evaluated as substitutes for repeated high-fidelity simulations.

### Support Vector Regression

Support Vector Regression is used to learn nonlinear relationships between the motor-design variables and the performance outputs.

The Radial Basis Function kernel is suitable for this problem because the motor responses vary nonlinearly across the design space.

### Artificial Neural Networks

Artificial Neural Networks are also trained as surrogate models. Their layered architecture allows them to approximate complex nonlinear mappings between motor geometry and multi-physics performance.

### Model Evaluation

The surrogate models are assessed using regression and contest-oriented evaluation methods, including:

- Predicted-versus-actual analysis
- Error-distribution analysis
- Interpolation performance
- Extrapolation performance
- Inverted Generational Distance
- Hypervolume
- Coverage

The thesis also compares surrogate-model performance across teams participating in the Galileo Ferraris competition.

---

## MATLAB–Python Integration

The machine-learning models are trained in Python and called directly from MATLAB during optimization.

The integration architecture consists of three layers.

### 1. Python Surrogate Layer

- SVR models are stored in serialized formats such as `.joblib`
- Neural-network models are stored in formats such as `.pt`
- A Python surrogate function accepts one design vector
- The function returns predicted motor-performance quantities

### 2. MATLAB Problem-Definition Layer

A custom PlatEMO problem class defines:

- Eight decision variables
- Two or more objectives
- Thermal and mechanical constraints
- The Python surrogate call used during candidate evaluation

A representative MATLAB–Python call is:

```matlab
result = pyrunfile( ...
    "surrogate.py", ...
    "output", ...
    x = py.list(solution) ...
);
```

The Python interpreter is configured from MATLAB using:

```matlab
pyenv(Version="C:\Path\To\Python\python.exe");
```

This approach allows MATLAB to use the Python models without launching a separate Python interface manually.

### 3. Optimization Layer

PlatEMO runs NSGA-III and repeatedly sends candidate designs to the Python surrogate models.

For each candidate:

1. MATLAB passes the eight design variables to Python.
2. Python predicts the required performance outputs.
3. MATLAB converts the predictions into objectives and constraints.
4. NSGA-III ranks the candidate relative to the population.
5. The next generation is created through selection, crossover, and mutation.

---

## Optimization Problem

The main two-objective problem is formulated as:

\[
\min_{\mathbf{x}}
\begin{bmatrix}
-T(\mathbf{x}) \\
TR(\mathbf{x})
\end{bmatrix}
\]

where:

- \(T(\mathbf{x})\) is electromagnetic torque
- \(TR(\mathbf{x})\) is torque ripple
- \(\mathbf{x}\) is the eight-variable motor-design vector

The negative sign converts torque maximization into a minimization objective.

### Primary Objectives

| ID | Objective | Direction |
|---|---|---|
| O1 | Electromagnetic torque | Maximize |
| O2 | Torque ripple | Minimize |

### Optional Objectives

The trade-off space can be extended by including:

| ID | Objective | Direction |
|---|---|---|
| O3 | Magnet mass | Minimize |
| O4 | Power factor | Maximize |

### Engineering Constraints

Candidate designs must satisfy:

\[
\sigma_{\mathrm{VM}} \leq 450\ \text{MPa}
\]

\[
T_{\mathrm{winding}} \leq 180^\circ\text{C}
\]

where:

- \(\sigma_{\mathrm{VM}}\) is the predicted Von Mises stress
- \(T_{\mathrm{winding}}\) is the predicted winding temperature

Designs that violate these limits are considered mechanically or thermally infeasible.

---

## NSGA-III Configuration

The thesis optimization uses the following NSGA-III settings:

| Parameter | Value |
|---|---:|
| Decision variables | 8 |
| Primary objectives | 2 |
| Population size | 100 |
| Generations | 150 |
| Mechanical constraint | 450 MPa |
| Thermal constraint | 180 °C |

NSGA-III is selected because its reference-direction mechanism helps preserve diversity across a multi-objective Pareto front.

---

## Optimization Outputs

The MATLAB–Python–PlatEMO workflow exports:

- Pareto-optimal objective values
- Corresponding motor-design variables
- Constraint status for each solution
- CSV files for further analysis
- Torque-versus-torque-ripple visualizations
- Data for comparison between SVR and neural-network surrogates

A conceptual Pareto front is shown below:

```text
Electromagnetic Torque
          ^
          |                         ●
          |                    ●
          |               ●
          |          ●
          |     ●
          +--------------------------------> Torque Ripple
```

Every point represents a non-dominated motor configuration. Improving one objective beyond a Pareto-optimal point requires sacrificing performance in at least one other objective.

---

## Galileo Ferraris Contest Context

Part of the research is connected to the **Galileo Ferraris competition**, which evaluates data-driven surrogate models for electrical-machine design.

The work examines:

- Interpolation performance within the known design domain
- Extrapolation performance outside the training region
- Regression accuracy across different surrogate approaches
- Pareto-set quality after optimization
- Hypervolume, IGD, and coverage
- Final verification using high-fidelity models

This contest context provides a structured benchmark for comparing surrogate-model reliability and optimization performance.

---

## Technologies

<div align="center">

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
<img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas"/>
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
<img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white" alt="Matplotlib"/>

<br/><br/>

<img src="https://img.shields.io/badge/MATLAB-0076A8?style=for-the-badge&logo=mathworks&logoColor=white" alt="MATLAB"/>
<img src="https://img.shields.io/badge/PlatEMO-NSGA--III-2563EB?style=for-the-badge" alt="PlatEMO NSGA-III"/>
<img src="https://img.shields.io/badge/SyRe-Electromagnetic%20FEA-00A98F?style=for-the-badge" alt="SyRe"/>
<img src="https://img.shields.io/badge/Optimization-Multi--Objective-0A2540?style=for-the-badge" alt="Multi-objective optimization"/>

</div>

---

## Reproducing the Workflow

The complete engineering sequence is:

1. Prepare and normalize the motor dataset in Python.
2. Split the data into training and testing subsets.
3. Train SVR and neural-network surrogate models.
4. Save the trained models locally.
5. Configure MATLAB to use the correct Python interpreter through `pyenv`.
6. Define the custom PlatEMO optimization problem.
7. Call the Python surrogate for every candidate design.
8. Run NSGA-III using the selected population and generation settings.
9. Export objective values, variables, and constraint information.
10. Visualize and interpret the Pareto front.
11. Validate selected designs using high-fidelity simulations.

> Exact script names and folder paths should match the files included in this repository. Avoid documenting commands or directories that are not actually present.

---

## Key Findings

The research demonstrates that:

- Machine-learning surrogates can substantially reduce the evaluation time required during motor optimization.
- SVR and neural networks can approximate nonlinear relationships between design variables and motor performance.
- MATLAB can directly evaluate Python-trained models during optimization.
- NSGA-III can generate a distributed set of trade-off solutions.
- Torque and torque ripple must be considered together rather than optimized independently.
- Thermal and mechanical constraints are essential for preventing infeasible designs.
- Extrapolation remains more challenging than interpolation.
- Final Pareto candidates should be verified using high-fidelity simulation.

---

## Limitations

The workflow has several important limitations:

- A surrogate is reliable only within, or close to, the domain represented by its training data.
- Extrapolated predictions may be physically unrealistic.
- Model accuracy depends strongly on dataset coverage and preprocessing quality.
- Surrogate-based optimization does not eliminate the need for final FEA validation.
- Additional objectives can increase the complexity of Pareto-front interpretation.
- Confidential or competition-restricted data may not be distributable in a public repository.

---

## Future Work

Potential extensions include:

- Active learning for targeted generation of new simulation samples
- Uncertainty-aware surrogate models
- Physics-informed machine learning
- Additional motor topologies
- Thermal and structural co-optimization
- Efficiency and material-cost objectives
- Automated FEA verification of selected Pareto solutions
- Improved extrapolation models
- Interactive design-space and Pareto-front dashboards

---

## Thesis

The complete thesis document is available in this repository:

[**Read the full MSc thesis**](Parthiban_Thesis_PrintVersion.pdf)

---

## Citation

```bibtex
@mastersthesis{parthiban2025computational,
  author  = {Bharath Kanaiah Parthiban},
  title   = {Computational Intelligence for the Design of Electrical Machines in the Automotive Sector},
  school  = {Politecnico di Torino},
  type    = {MSc Thesis in Automotive Engineering},
  year    = {2025},
  note    = {Academic Year 2024/2025}
}
```

---

## Author

<div align="center">

### Bharath Kanaiah Parthiban

MSc Automotive Engineering  
Politecnico di Torino

<a href="https://github.com/bharath153">
  <img src="https://img.shields.io/badge/GitHub-bharath153-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub profile"/>
</a>

&nbsp;

<a href="https://github.com/bharath153?tab=repositories">
  <img src="https://img.shields.io/badge/View%20Repositories-0A66C2?style=for-the-badge&logo=github&logoColor=white" alt="View repositories"/>
</a>

<br/><br/>

<i>Electric Machines · Machine Learning · Multi-Objective Optimization</i>

</div>

<br/>

<img
  width="100%"
  src="https://capsule-render.vercel.app/api?type=waving&height=100&section=footer&color=0:00D4AA,50:0066FF,100:0A2540"
  alt="Footer banner"
/>
