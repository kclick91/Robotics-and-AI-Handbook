# Robotics & AI Master Handbook

A single-file reference to how modern robotics and artificial intelligence actually work: the core concepts, the equations that matter, and the tools you can use to **simulate and test** each idea before trusting it on hardware or in production.

**Goal:** after working through this document, you should be able to (1) explain what each major technique does and why it works, (2) pick an appropriate approach for a real problem, and (3) design a test that tells you whether it works.

> Equations are written in LaTeX and render natively on GitHub (`$...$` inline, `$$...$$` block).

---

## Table of Contents

0. [How to use this handbook](#0-how-to-use-this-handbook)
1. [Mathematical foundations](#1-mathematical-foundations)
2. [Robot fundamentals: kinematics, dynamics, actuation](#2-robot-fundamentals)
3. [Control](#3-control)
4. [State estimation and sensor fusion](#4-state-estimation-and-sensor-fusion)
5. [Perception and computer vision](#5-perception-and-computer-vision)
6. [Localization, mapping, and SLAM](#6-localization-mapping-and-slam)
7. [Motion planning and navigation](#7-motion-planning-and-navigation)
8. [Manipulation, legged locomotion, aerial and multi-robot systems](#8-manipulation-legged-locomotion-aerial-and-multi-robot-systems)
9. [Machine learning foundations](#9-machine-learning-foundations)
10. [Deep learning architectures](#10-deep-learning-architectures)
11. [Reinforcement learning](#11-reinforcement-learning)
12. [Imitation, offline, and model-based learning](#12-imitation-offline-and-model-based-learning)
13. [Large language models, VLMs, and robot foundation models](#13-large-language-models-vlms-and-robot-foundation-models)
14. [Simulation platforms and sim-to-real](#14-simulation-platforms-and-sim-to-real)
15. [Software stack and middleware](#15-software-stack-and-middleware)
16. [Safety, verification, and standards](#16-safety-verification-and-standards)
17. [Decision frameworks](#17-decision-frameworks)
18. [Learning path and references](#18-learning-path-and-references)
19. [Glossary](#19-glossary)

---

## 0. How to use this handbook

Every concept follows the same pattern:

| Part | Purpose |
|---|---|
| **What it is** | Plain-language definition |
| **Key equations** | The few formulas that define the idea |
| **Simulate / test with** | Tools, libraries, and platforms to experiment safely |
| **Decision notes** | When to use it, when not to, and common failure modes |

**Reading order.** If you are new, read sections 1-3, 9, and 11 first, then branch out. If you already build robots, jump to sections 4-8 and 14-17. If you already build ML systems, jump to sections 2-8 and 16.

**Tool versions drift.** Tool names here are stable, but APIs and maintenance status change. Check each project's repository before adopting it.

### Notation

| Symbol | Meaning |
|---|---|
| $x, u, z$ | state, control input, measurement |
| $q, \dot q, \ddot q$ | joint positions, velocities, accelerations |
| $T \in SE(3)$ | rigid-body transform (rotation + translation) |
| $\theta$ | learnable parameters (ML) or joint angle (robotics, by context) |
| $s, a, r$ | RL state, action, reward |
| $\pi$ | policy |
| $\gamma$ | discount factor |
| $\mathcal{N}(\mu,\Sigma)$ | Gaussian with mean $\mu$, covariance $\Sigma$ |
| $\nabla_\theta$ | gradient with respect to $\theta$ |

---

## 1. Mathematical foundations

Everything later is built from four areas: linear algebra, probability, optimization, and calculus.

### 1.1 Linear algebra and 3D geometry

**What it is.** Vectors, matrices, and transformations. Robots live in 3D space, so rotations and rigid transforms are the daily vocabulary.

**Key equations**

Eigen-decomposition and singular value decomposition (SVD):

$$A v = \lambda v \qquad\qquad A = U \Sigma V^\top$$

Rotation matrices form the group $SO(3)$:

$$R^\top R = I, \qquad \det R = 1$$

Homogeneous transform (rotation $R$, translation $p$), which composes by matrix multiplication:

$$T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}, \qquad T_{A}^{C} = T_{A}^{B}\, T_{B}^{C}$$

Unit quaternion $q = (w, x, y, z)$ with $\lVert q \rVert = 1$ rotates a vector $v$ by

$$v' = q \otimes (0, v) \otimes q^{-1}$$

Least squares (the workhorse behind calibration, regression, SLAM):

$$x^\star = \arg\min_x \lVert Ax - b\rVert^2 \;\Rightarrow\; x^\star = (A^\top A)^{-1} A^\top b = A^{+} b$$

**Simulate / test with:** NumPy, SciPy, SymPy, Eigen (C++), `scipy.spatial.transform.Rotation`, `transforms3d`, Peter Corke's Spatial Maths for Python, MATLAB, Julia `LinearAlgebra`, 3Blue1Brown's *Essence of Linear Algebra* for intuition.

**Decision notes.** Prefer quaternions or rotation matrices over Euler angles in code (Euler angles suffer gimbal lock). Always normalize quaternions after integration. Condition number $\kappa(A)=\sigma_{\max}/\sigma_{\min}$ tells you whether a linear solve can be trusted.

### 1.2 Probability and statistics

**What it is.** The language of uncertainty. Sensors are noisy, environments are partially observable, and learned models are uncertain.

**Key equations**

Bayes' rule:

$$P(x\mid z) = \frac{P(z\mid x)\,P(x)}{P(z)}$$

Multivariate Gaussian:

$$\mathcal{N}(x;\mu,\Sigma) = \frac{1}{\sqrt{(2\pi)^n \lvert\Sigma\rvert}} \exp\!\Big(-\tfrac12 (x-\mu)^\top \Sigma^{-1}(x-\mu)\Big)$$

Expectation, variance, covariance:

$$\mathbb{E}[X]=\sum_x x\,p(x), \qquad \mathrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$$

Entropy and KL divergence (used in RL, VAEs, RLHF):

$$H(p) = -\sum_x p(x)\log p(x), \qquad D_{KL}(p\Vert q)=\sum_x p(x)\log\frac{p(x)}{q(x)}$$

Maximum likelihood estimation (MLE):

$$\hat\theta = \arg\max_\theta \sum_{i} \log p(x_i\mid\theta)$$

**Simulate / test with:** NumPy/SciPy `stats`, `scipy.stats.multivariate_normal`, PyMC, NumPyro, TensorFlow Probability, `rliable` (statistically sound RL evaluation), Jupyter for Monte Carlo experiments.

**Decision notes.** Most "it works on my robot" claims are single-run anecdotes. Run many trials, report confidence intervals, and treat noise as a first-class part of the problem.

### 1.3 Optimization

**What it is.** Finding the best parameters, trajectory, or control under constraints. Training a network, planning a path, and tuning a controller are all optimization.

**Key equations**

Gradient descent and its Newton variant:

$$\theta_{k+1} = \theta_k - \alpha \nabla f(\theta_k) \qquad\qquad \theta_{k+1} = \theta_k - H^{-1}\nabla f(\theta_k)$$

Constrained optimization with the Lagrangian and KKT conditions:

$$\min_x f(x)\ \text{s.t.}\ g(x)\le 0,\ h(x)=0 \;\Rightarrow\; \mathcal{L}(x,\lambda,\nu)=f(x)+\lambda^\top g(x)+\nu^\top h(x)$$

Quadratic program (the form behind MPC and many whole-body controllers):

$$\min_x \tfrac12 x^\top P x + q^\top x \quad \text{s.t.}\quad Gx\le h,\ Ax=b$$

Gauss-Newton / Levenberg-Marquardt for nonlinear least squares (bundle adjustment, SLAM, calibration):

$$\Delta x = -(J^\top J + \lambda I)^{-1} J^\top r$$

**Simulate / test with:** CVXPY, OSQP, CasADi, IPOPT, SciPy `optimize`, Ceres Solver, GTSAM, g2o, JAX/PyTorch autodiff, Optuna (hyperparameters).

**Decision notes.** Convex problems have reliable global solutions and fast solvers; non-convex problems (neural nets, most trajectory optimization) depend on initialization. Always check constraint satisfaction, not just cost.

### 1.4 Calculus and dynamical systems

**What it is.** Rates of change. A robot is a dynamical system $\dot x = f(x,u)$; learning is a dynamical system on parameters.

**Key equations**

Chain rule (the basis of backpropagation):

$$\frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial y}\frac{\partial y}{\partial h}\frac{\partial h}{\partial \theta}$$

Continuous and discrete dynamics, and Euler integration:

$$\dot x = f(x,u) \qquad x_{k+1} = x_k + f(x_k,u_k)\,\Delta t$$

Linearization about an operating point $(x_0,u_0)$:

$$\delta\dot x \approx A\,\delta x + B\,\delta u,\quad A=\frac{\partial f}{\partial x}\Big|_{0},\ B=\frac{\partial f}{\partial u}\Big|_{0}$$

**Simulate / test with:** SciPy `solve_ivp`, JAX, PyTorch autograd, SymPy (symbolic Jacobians), Simulink, Modelica/OpenModelica, Drake.

**Decision notes.** Integration step size matters. Explicit Euler is cheap but can go unstable on stiff systems; use RK4 or implicit integrators when simulation blows up.

---

## 2. Robot fundamentals

### 2.1 Forward and inverse kinematics

**What it is.** Forward kinematics (FK) maps joint angles to end-effector pose. Inverse kinematics (IK) finds joint angles that achieve a desired pose.

**Key equations**

Denavit-Hartenberg link transform and FK chain:

$$A_i = R_z(\theta_i)\,T_z(d_i)\,T_x(a_i)\,R_x(\alpha_i), \qquad T_0^n(q)=A_1 A_2\cdots A_n$$

Differential kinematics with the Jacobian $J(q)$:

$$\dot x = J(q)\,\dot q$$

Jacobian-based IK (damped least squares, robust near singularities):

$$\Delta q = J^\top\big(JJ^\top + \lambda^2 I\big)^{-1} e$$

Singularities occur where $\det\!\big(JJ^\top\big)=0$. Manipulability measure:

$$w(q)=\sqrt{\det\!\big(J J^\top\big)}$$

**Simulate / test with:** Robotics Toolbox for Python, Modern Robotics (Lynch & Park) library, Pinocchio, KDL, TRAC-IK, IKFast, MoveIt 2, PyBullet, MuJoCo, Drake, URDF viewers (`urdf-viz`, RViz2), Isaac Sim.

**Decision notes.** Analytical IK is fast but robot-specific; numerical IK is general but needs good seeds and joint-limit handling. Redundant arms (7+ DoF) give null-space freedom for secondary objectives.

### 2.2 Mobile robot kinematics

**What it is.** Motion models for wheeled, tracked, and car-like robots.

**Key equations**

Differential drive (wheel speeds $v_r, v_l$, wheel separation $L$):

$$v=\frac{v_r+v_l}{2},\quad \omega=\frac{v_r-v_l}{L},\quad \dot x=v\cos\theta,\ \dot y=v\sin\theta,\ \dot\theta=\omega$$

Kinematic bicycle model (steering angle $\delta$, wheelbase $L$):

$$\dot x=v\cos\theta,\quad \dot y=v\sin\theta,\quad \dot\theta=\frac{v}{L}\tan\delta$$

Wheel odometry integration:

$$x_{k+1}=x_k+v\,\Delta t\cos\theta_k,\quad y_{k+1}=y_k+v\,\Delta t\sin\theta_k,\quad \theta_{k+1}=\theta_k+\omega\,\Delta t$$

**Simulate / test with:** Gazebo, Webots, CoppeliaSim, Stage, `ros2_control` diff-drive controller, Nav2 with TurtleBot3/4, PythonRobotics, CARLA (cars), F1TENTH simulator.

**Decision notes.** Odometry drift is unbounded; never rely on it alone for long-term position. Nonholonomic constraints (cannot move sideways) shape which planners are valid.

### 2.3 Dynamics

**What it is.** How forces and torques produce motion. Needed for torque control, accurate simulation, and model-based control.

**Key equations**

Manipulator equation of motion (inertia $M$, Coriolis/centrifugal $C$, gravity $g$):

$$M(q)\ddot q + C(q,\dot q)\dot q + g(q) = \tau + J^\top F_{ext}$$

Lagrangian derivation (kinetic energy $T$, potential energy $V$):

$$\mathcal{L}=T-V,\qquad \frac{d}{dt}\frac{\partial\mathcal{L}}{\partial\dot q}-\frac{\partial\mathcal{L}}{\partial q}=\tau$$

Newton-Euler for a rigid body (mass $m$, inertia $I$):

$$F=m\dot v,\qquad \tau = I\dot\omega+\omega\times I\omega$$

Rigid-body algorithms: Recursive Newton-Euler (inverse dynamics, $O(n)$), Articulated Body Algorithm (forward dynamics, $O(n)$).

**Simulate / test with:** MuJoCo, Drake, Pinocchio, RBDL, Bullet/PyBullet, Isaac Sim (PhysX), Genesis, Simscape Multibody, DART.

**Decision notes.** Model error (friction, flexibility, payload) is usually the limiting factor. If your dynamics model is poor, prefer robust or adaptive control, or learn the residual.

### 2.4 Actuators and sensors

**What it is.** The physical interface to the world.

**Key equations**

Brushed/BLDC motor (torque constant $k_t$, back-EMF constant $k_e$, resistance $R$):

$$\tau = k_t\, i, \qquad V = iR + k_e\,\omega$$

Gear reduction (ratio $N$, efficiency $\eta$): $\tau_{out}=N\eta\,\tau_{motor}$, $\omega_{out}=\omega_{motor}/N$.

Simple IMU measurement model (bias $b$, noise $n$):

$$\omega_{meas}=\omega+b_g+n_g, \qquad a_{meas}=R^\top(a-g)+b_a+n_a$$

Signal-to-noise and Nyquist: sample at $f_s > 2 f_{max}$.

**Common sensors:** encoders, IMU, GPS/GNSS, 2D/3D LiDAR, RGB and depth cameras, radar, force-torque sensors, tactile sensors, ultrasonic.

**Simulate / test with:** Gazebo sensor plugins, Isaac Sim sensors, Webots, CARLA sensor suite, `allan_variance_ros` (IMU noise), Simulink motor models, MATLAB Sensor Fusion Toolbox.

**Decision notes.** Pick sensors by failure mode: cameras fail in glare/dark, LiDAR in rain/glass, GPS in canyons/indoors, IMUs drift. Redundant, complementary sensing beats a single "best" sensor.

---

## 3. Control

### 3.1 PID control

**What it is.** The default feedback controller: react to present error, accumulated error, and error trend.

**Key equations**

$$u(t)=K_p e(t)+K_i\!\int_0^t e(\tau)\,d\tau+K_d\,\dot e(t),\qquad e=r-y$$

Second-order response (natural frequency $\omega_n$, damping $\zeta$):

$$G(s)=\frac{\omega_n^2}{s^2+2\zeta\omega_n s+\omega_n^2}$$

Rule of thumb: overshoot $\approx \exp\!\big(-\pi\zeta/\sqrt{1-\zeta^2}\big)$.

**Simulate / test with:** `python-control`, MATLAB Control System Toolbox, Simulink, Ziegler-Nichols/relay auto-tune, PlotJuggler (log inspection), `ros2_control`, PX4 SITL, Gazebo.

**Decision notes.** Add anti-windup, derivative filtering, and output saturation. PID is enough for most single-loop problems; reach for model-based control only when coupling, constraints, or performance demand it.

### 3.2 State-space control and stability

**What it is.** Describe the system as $\dot x = Ax+Bu$ and reason about stability, controllability, and observability.

**Key equations**

$$\dot x=Ax+Bu,\qquad y=Cx+Du$$

Controllability and observability rank tests:

$$\operatorname{rank}\begin{bmatrix}B & AB & \cdots & A^{n-1}B\end{bmatrix}=n,\qquad \operatorname{rank}\begin{bmatrix}C\\ CA\\ \vdots\\ CA^{n-1}\end{bmatrix}=n$$

Lyapunov stability: if $V(x)>0$ and $\dot V(x)<0$, the equilibrium is asymptotically stable.

Pole placement: choose $K$ so that eigenvalues of $A-BK$ lie in the left half-plane.

**Simulate / test with:** `python-control`, MATLAB/Simulink, SciPy `signal`, Drake, `slycot`.

### 3.3 Optimal control: LQR

**What it is.** Choose the feedback gain that minimizes a quadratic cost trading state error against control effort.

**Key equations**

$$J=\int_0^\infty \big(x^\top Q x+u^\top R u\big)\,dt,\qquad u=-Kx,\quad K=R^{-1}B^\top P$$

Continuous algebraic Riccati equation:

$$A^\top P+PA-PBR^{-1}B^\top P+Q=0$$

**Simulate / test with:** `scipy.linalg.solve_continuous_are`, `python-control` (`lqr`), Drake (`LinearQuadraticRegulator`), MATLAB `lqr`, OpenAI Gym Pendulum/CartPole as test beds.

**Decision notes.** LQR is optimal only for the linearized model near its operating point. Tune $Q$ and $R$ by intent (Bryson's rule: inverse square of max acceptable value).

### 3.4 Model Predictive Control (MPC)

**What it is.** At every step, solve a finite-horizon optimization with the model and constraints, apply the first action, repeat.

**Key equations**

$$\min_{u_{0:N-1}}\ \sum_{k=0}^{N-1}\ \ell(x_k,u_k)+\ell_N(x_N)\quad\text{s.t.}\quad x_{k+1}=f(x_k,u_k),\ \ x_k\in\mathcal{X},\ u_k\in\mathcal{U}$$

**Simulate / test with:** CasADi, acados, do-mpc, OSQP/`osqp`, CVXPY, `mpc.pytorch`, Crocoddyl, MATLAB MPC Toolbox, FORCESPRO, Drake.

**Decision notes.** MPC handles constraints and preview naturally, but needs a real-time-capable solver and a decent model. Check worst-case solve time, not average.

### 3.5 Nonlinear, robot-specific, and adaptive control

**Key equations**

Computed-torque (feedback linearization) control:

$$\tau = M(q)\big(\ddot q_d + K_d\dot e + K_p e\big)+C(q,\dot q)\dot q+g(q)$$

Impedance control (render the robot as a mass-spring-damper):

$$M_d\ddot e + D_d\dot e + K_d e = F_{ext}$$

Control Barrier Function (CBF) safety constraint for safe set $\{x: h(x)\ge 0\}$:

$$\dot h(x,u)\ge-\alpha\big(h(x)\big)$$

Sliding mode, adaptive, and robust ($H_\infty$) control address model uncertainty.

**Simulate / test with:** Drake, MuJoCo, Pinocchio, `safe-control-gym`, Simulink, Gazebo, PyBullet.

**Decision notes.** Use impedance/force control for contact-rich tasks (assembly, human interaction). Use CBFs or shielding to add hard safety guarantees on top of a learned policy.

---

## 4. State estimation and sensor fusion

### 4.1 Kalman filter family

**What it is.** Recursively fuse a motion model with noisy measurements to estimate state and its uncertainty.

**Key equations**

Predict:

$$\hat x_k^- = F\hat x_{k-1}+Bu_k,\qquad P_k^- = FP_{k-1}F^\top+Q$$

Update:

$$K_k=P_k^-H^\top\big(HP_k^-H^\top+R\big)^{-1},\quad \hat x_k=\hat x_k^-+K_k\big(z_k-H\hat x_k^-\big),\quad P_k=(I-K_kH)P_k^-$$

Extended Kalman filter (EKF): replace $F,H$ with Jacobians $F=\partial f/\partial x,\ H=\partial h/\partial x$.

Unscented Kalman filter (UKF): propagate sigma points through the nonlinear model instead of linearizing.

**Simulate / test with:** FilterPy, `robot_localization` (ROS), `scipy`, GTSAM, MATLAB Sensor Fusion and Tracking Toolbox, PX4 EKF2 (SITL), Kalibr (camera-IMU calibration).

**Decision notes.** Check innovation (residual) statistics: they should be zero-mean and consistent with $S=HPH^\top+R$ (NIS/NEES tests). Mis-tuned $Q$ and $R$ are the most common cause of divergence.

### 4.2 Particle filter

**What it is.** Represent the belief with weighted samples; handles non-Gaussian, multi-modal distributions.

**Key equations**

$$w_k^{(i)}\propto w_{k-1}^{(i)}\,p\big(z_k\mid x_k^{(i)}\big),\qquad N_{eff}=\frac{1}{\sum_i (w^{(i)})^2}$$

Resample when $N_{eff}$ falls below a threshold (e.g., $N/2$).

**Simulate / test with:** Nav2 AMCL, `pfilter`, FilterPy, PythonRobotics, Probabilistic Robotics code examples.

### 4.3 Complementary and factor-graph fusion

**Key equations**

Complementary filter (gyro for high frequency, accelerometer for low frequency):

$$\hat\theta_k=\alpha\big(\hat\theta_{k-1}+\omega_k\Delta t\big)+(1-\alpha)\,\theta_{acc,k}$$

Factor-graph smoothing (MAP estimate over a window or whole trajectory):

$$X^\star=\arg\min_X\sum_i \lVert f_i(X_i)-z_i\rVert^2_{\Sigma_i}$$

**Simulate / test with:** GTSAM (iSAM2), Madgwick/Mahony filters, `imufusion`, OpenVINS, VINS-Fusion, Kimera.

---

## 5. Perception and computer vision

### 5.1 Camera geometry and calibration

**What it is.** How 3D points become pixels, and how to recover geometry from images.

**Key equations**

Pinhole projection (intrinsics $K$, extrinsics $[R\,|\,t]$):

$$\lambda\begin{bmatrix}u\\v\\1\end{bmatrix}=K\,[R\,|\,t]\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix},\qquad K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}$$

Stereo depth from disparity $d$, focal length $f$, baseline $B$:

$$Z=\frac{fB}{d}$$

Epipolar constraint and reprojection error:

$$x_2^\top F x_1=0,\qquad E=\sum_i\lVert u_i-\pi(K,R,t,X_i)\rVert^2$$

**Simulate / test with:** OpenCV (calibration, stereo, PnP), Kalibr, COLMAP, Open3D, Kornia, Blender (synthetic data), Isaac Sim/Replicator, Gazebo cameras.

**Decision notes.** Calibrate intrinsics and extrinsics, and re-check after any mechanical shock. A sub-pixel calibration error can become centimeters of 3D error at range.

### 5.2 Deep-learning perception

**What it is.** Classification, object detection, segmentation, depth estimation, tracking, and pose estimation using neural networks.

**Key equations**

Intersection over Union and detection metrics:

$$\mathrm{IoU}=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert},\quad \mathrm{Precision}=\frac{TP}{TP+FP},\quad \mathrm{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2PR}{P+R}$$

Focal loss (handles class imbalance in detection):

$$FL(p_t)=-(1-p_t)^\gamma\log p_t$$

mAP is the mean over classes of the area under the precision-recall curve.

**Model families:** YOLO, DETR, Faster R-CNN (detection); Mask R-CNN, SAM/SAM 2 (segmentation); Depth Anything, MiDaS (monocular depth); FoundationPose (6D pose); DINOv2, CLIP (features).

**Simulate / test with:** PyTorch/torchvision, Ultralytics, Detectron2, MMDetection, Hugging Face, ONNX Runtime, TensorRT, Roboflow, CVAT/Label Studio (labeling), Isaac Sim Replicator and BlenderProc (synthetic data), COCO eval tools.

**Decision notes.** Accuracy on a benchmark is not accuracy on your data. Hold out data from a different day, site, and sensor. Measure latency and memory on the target compute (Jetson, edge TPU), not on a workstation.

### 5.3 Point clouds and 3D registration

**Key equations**

Iterative Closest Point (ICP) objective:

$$\min_{R,t}\sum_i\lVert R p_i+t-q_{c(i)}\rVert^2$$

Closed-form alignment for known correspondences uses SVD of the cross-covariance $H=\sum_i p_i' q_i'^\top$, giving $R=VU^\top$.

**Simulate / test with:** Open3D, PCL, `small_gicp`, KISS-ICP, CloudCompare, TEASER++.

### 5.4 Neural scene representations

**Key equations**

Volume rendering used by NeRF and 3D Gaussian Splatting:

$$C=\sum_i T_i\,\alpha_i\,c_i,\qquad T_i=\prod_{j<i}(1-\alpha_j)$$

**Simulate / test with:** Nerfstudio, gsplat, 3DGS reference implementation, COLMAP, Isaac Sim (importing reconstructed scenes).

---

## 6. Localization, mapping, and SLAM

### 6.1 Occupancy grids and mapping

**Key equations**

Log-odds occupancy update (cell $m$, measurement $z_t$):

$$l_t(m)=l_{t-1}(m)+\log\frac{p(m\mid z_t)}{1-p(m\mid z_t)}-l_0,\qquad p=1-\frac{1}{1+e^{l}}$$

**Simulate / test with:** Nav2 map server, `slam_toolbox`, Cartographer, OctoMap, `grid_map`, Voxblox, nvblox.

### 6.2 SLAM (Simultaneous Localization and Mapping)

**What it is.** Build a map while localizing in it. Modern systems are graph-based: poses and landmarks are nodes, measurements are constraints.

**Key equations**

Pose-graph optimization with relative-pose measurements $\tilde T_{ij}$ and information matrix $\Omega_{ij}$:

$$X^\star=\arg\min_X\sum_{(i,j)}e_{ij}^\top\Omega_{ij}\,e_{ij},\qquad e_{ij}=\log\!\big(\tilde T_{ij}^{-1}T_i^{-1}T_j\big)^\vee$$

Visual bundle adjustment:

$$\min_{\{T_k\},\{X_i\}}\sum_{k,i}\rho\big(\lVert u_{ki}-\pi(T_k,X_i)\rVert^2_\Sigma\big)$$

**Systems to try:** ORB-SLAM3 (visual/visual-inertial), VINS-Fusion, OpenVINS, LIO-SAM and FAST-LIO2 (LiDAR-inertial), RTAB-Map, Kimera, `slam_toolbox` (2D), Cartographer, DROID-SLAM (learned).

**Simulate / test with:** EuRoC, KITTI, TUM-RGBD, Hilti, and Newer College datasets; `evo` for trajectory error (ATE/RPE); Gazebo/Isaac Sim for synthetic runs; GTSAM, g2o, Ceres for building your own.

**Decision notes.** Loop closure and place recognition are what bound long-term drift. Evaluate with Absolute Trajectory Error:

$$\mathrm{ATE}=\sqrt{\tfrac1N\sum_i\lVert \hat p_i-p_i\rVert^2}$$

Textureless corridors, glass, and dynamic crowds break many SLAM systems; test in them.

---

## 7. Motion planning and navigation

### 7.1 Search-based planning

**What it is.** Find a collision-free path through a graph or grid.

**Key equations**

A* evaluation function (cost-so-far $g$, heuristic $h$; optimal if $h$ is admissible, i.e. never overestimates):

$$f(n)=g(n)+h(n)$$

Dijkstra is A* with $h=0$. Common heuristics: Euclidean, Manhattan, octile.

**Simulate / test with:** PythonRobotics, Nav2 planners (NavFn, Smac), `grid_map`, OMPL, MovingAI benchmarks, Gazebo, Webots.

**Decision notes.** Great for low-dimensional problems (2D/3D grids). Cost explodes in high-dimensional configuration spaces; switch to sampling-based planners.

### 7.2 Sampling-based planning

**What it is.** Randomly sample the configuration space $\mathcal{C}$ and connect feasible samples. Handles arms with 6+ joints.

**Key equations**

Probabilistic completeness: probability of finding a path (if one exists) approaches 1 as samples go to infinity.

RRT* rewiring radius, which gives asymptotic optimality (dimension $d$, $n$ samples):

$$r_n=\gamma\left(\frac{\log n}{n}\right)^{1/d}$$

**Algorithms:** PRM, RRT, RRT-Connect, RRT*, BIT*, FMT*, Informed RRT*.

**Simulate / test with:** OMPL, MoveIt 2, `pybullet_planning`, VAMP/cuRobo (GPU-accelerated), Drake, Klampt.

**Decision notes.** Paths are jagged; always smooth or time-parameterize afterward (e.g., TOPP-RA, Ruckig).

### 7.3 Trajectory generation and optimization

**Key equations**

Quintic polynomial (zero velocity and acceleration at both ends):

$$q(t)=a_0+a_1t+a_2t^2+a_3t^3+a_4t^4+a_5t^5$$

Minimum-jerk objective:

$$\min\int_0^T\lVert\dddot q(t)\rVert^2\,dt$$

Trajectory optimization (collocation or shooting) with dynamics constraints:

$$\min_{x_{0:N},u_{0:N-1}}\sum_k\ell(x_k,u_k)\ \ \text{s.t.}\ \ x_{k+1}=f(x_k,u_k),\ g(x_k,u_k)\le 0$$

**Simulate / test with:** Ruckig, TOPP-RA, TrajOpt, CHOMP, STOMP, Drake `DirectCollocation`, CasADi, Crocoddyl, GPMP2.

### 7.4 Reactive navigation and local planning

**Key equations**

Artificial potential field (attractive + repulsive):

$$U=\tfrac12k_a\lVert q-q_g\rVert^2+\begin{cases}\tfrac12\eta\big(\tfrac1\rho-\tfrac1{\rho_0}\big)^2&\rho\le\rho_0\\0&\rho>\rho_0\end{cases}$$

Pure pursuit steering toward a look-ahead point at distance $\ell_d$:

$$\delta=\arctan\!\left(\frac{2L\sin\alpha}{\ell_d}\right)$$

Dynamic Window Approach (DWA): choose $(v,\omega)$ in the reachable window maximizing a weighted score of heading, clearance, and speed. Velocity Obstacles / ORCA handle moving agents.

**Simulate / test with:** Nav2 (DWB, MPPI, RPP controllers), TurtleBot3/4 in Gazebo, `ros2 nav2` tutorials, RVO2 library, CrowdNav, Flatland, F1TENTH.

**Decision notes.** Local minima trap potential fields. Layer a global planner (route) with a local planner (obstacle avoidance) plus a safety stop.

---

## 8. Manipulation, legged locomotion, aerial and multi-robot systems

### 8.1 Grasping and manipulation

**Key equations**

Coulomb friction cone (no slip if tangential force within cone, friction coefficient $\mu$):

$$\lVert f_t\rVert\le\mu f_n$$

Grasp map relating contact forces $f_c$ to object wrench $w$:

$$w=G f_c$$

Force closure: the contact wrenches can resist any external wrench.

**Approaches:** analytic grasp planning, learned grasp detection (GraspNet, Contact-GraspNet, AnyGrasp), visuomotor policies (diffusion policy, ACT), task-and-motion planning (TAMP).

**Simulate / test with:** MuJoCo, robosuite, ManiSkill, Isaac Lab, PyBullet, RLBench, Meta-World, LIBERO, MoveIt 2, Drake, GraspIt!, Dex-Net.

**Decision notes.** Contact is the hard part; simulation friction and compliance rarely match reality. Test on the real object set, including slippery, deformable, and transparent items.

### 8.2 Legged and humanoid locomotion

**Key equations**

Linear Inverted Pendulum Model (LIPM; CoM height $z_c$, center of pressure $p$):

$$\ddot x=\frac{g}{z_c}(x-p)$$

Zero Moment Point (ZMP):

$$x_{zmp}=x_{com}-\frac{z_{com}}{g}\ddot x_{com}$$

Capture point (where to step to come to rest, $\omega_0=\sqrt{g/z_c}$):

$$\xi=x+\frac{\dot x}{\omega_0}$$

**Approaches:** ZMP/preview control, whole-body control and MPC (QP-based), RL-trained locomotion policies with domain randomization (now state of the art for quadrupeds and increasingly humanoids).

**Simulate / test with:** MuJoCo / MuJoCo Playground, Isaac Lab, Genesis, legged_gym / rsl_rl, Drake, RaiSim, PyBullet, Brax, Gazebo with `ros2_control`.

### 8.3 Aerial robots (UAVs)

**Key equations**

Quadrotor rigid-body dynamics (mass $m$, thrust $T$ along body $z$, inertia $J$, body rates $\omega$, torques $\tau$):

$$m\ddot p=-mg\,e_3+R\,T\,e_3,\qquad J\dot\omega=\tau-\omega\times J\omega$$

Differential flatness: positions and yaw (and derivatives) parametrize the whole trajectory, enabling minimum-snap planning:

$$\min\int\lVert p^{(4)}(t)\rVert^2dt$$

**Simulate / test with:** PX4 SITL + Gazebo, ArduPilot SITL, Flightmare, Aerial Gym, gym-pybullet-drones, Isaac Sim (Pegasus), AirSim (archived; community forks exist), Crazyflie + Crazyswarm.

### 8.4 Multi-robot systems and swarms

**What it is.** Coordinating many robots: task allocation, formation, coverage, consensus, and communication.

**Key equations**

Graph Laplacian $L=D-A$ and consensus dynamics (all agents converge to a common value on a connected graph):

$$\dot x_i=-\sum_{j\in\mathcal{N}_i}a_{ij}(x_i-x_j)\;\Longleftrightarrow\;\dot x=-Lx$$

Convergence rate is set by the algebraic connectivity $\lambda_2(L)$.

Task assignment as a linear program (cost $c_{ij}$ of robot $i$ doing task $j$), solvable by the Hungarian algorithm:

$$\min\sum_{ij}c_{ij}x_{ij}\ \ \text{s.t.}\ \ \sum_jx_{ij}=1,\ \sum_ix_{ij}=1,\ x_{ij}\in\{0,1\}$$

Coverage control (Lloyd's algorithm): move each robot toward the density-weighted centroid of its Voronoi cell.

Multi-agent path finding (MAPF): conflict-based search (CBS) finds collision-free joint paths.

**Simulate / test with:** Gazebo / Isaac Sim with multiple namespaces, ROS 2 multi-robot launch, Webots, Robotarium (remote swarm testbed), ARGoS, CoppeliaSim, PettingZoo / MPE / SMAC / VMAS (multi-agent RL), PythonRobotics, `mapf` benchmarks.

**Decision notes.** Decentralized designs scale and tolerate failure but are harder to prove correct; centralized designs are simpler but create a single point of failure and a bandwidth bottleneck. Simulate lossy and delayed communication, not only ideal links.

### 8.5 Human-robot interaction (HRI)

**Key concepts:** shared autonomy, intent prediction, speed-and-separation monitoring, power-and-force limiting, natural-language and gesture interfaces, trust calibration.

**Simulate / test with:** Wizard-of-Oz studies, CrowdNav and social-navigation simulators (SocNavBench, Arena-Rosnav), Habitat 3.0, human-motion datasets (AMASS), user studies with validated questionnaires (NASA-TLX, SUS).

---

## 9. Machine learning foundations

### 9.1 Supervised learning

**What it is.** Learn a function $f_\theta$ from labeled examples by minimizing a loss.

**Key equations**

Empirical risk minimization:

$$\hat\theta=\arg\min_\theta\ \frac1N\sum_{i=1}^N\ell\big(f_\theta(x_i),y_i\big)+\lambda\,\Omega(\theta)$$

Mean squared error and cross-entropy:

$$\ell_{MSE}=\frac1N\sum_i(y_i-\hat y_i)^2,\qquad \ell_{CE}=-\sum_c y_c\log\hat y_c$$

Softmax and sigmoid:

$$\mathrm{softmax}(z)_c=\frac{e^{z_c}}{\sum_k e^{z_k}},\qquad \sigma(z)=\frac1{1+e^{-z}}$$

Bias-variance decomposition:

$$\mathbb{E}\big[(y-\hat f(x))^2\big]=\mathrm{Bias}^2+\mathrm{Variance}+\sigma^2_{noise}$$

Regularization: L2 (ridge) $\Omega=\lVert\theta\rVert_2^2$, L1 (lasso) $\Omega=\lVert\theta\rVert_1$, dropout, early stopping, data augmentation.

**Simulate / test with:** scikit-learn, XGBoost/LightGBM, PyTorch, JAX, TensorFlow/Keras, Weights & Biases, MLflow, TensorBoard, Optuna, Hugging Face Datasets.

**Decision notes.** Start with a simple baseline (linear model, gradient-boosted trees). Use train/validation/test splits that mirror deployment (split by time, site, or robot, not randomly). Beware data leakage.

### 9.2 Unsupervised and self-supervised learning

**Key equations**

K-means objective: $\min\sum_k\sum_{x\in C_k}\lVert x-\mu_k\rVert^2$.

PCA: top eigenvectors of the covariance $\Sigma=\tfrac1N X^\top X$.

Contrastive loss (InfoNCE, used by CLIP, SimCLR):

$$\mathcal{L}=-\log\frac{\exp(\mathrm{sim}(z_i,z_j)/\tau)}{\sum_k\exp(\mathrm{sim}(z_i,z_k)/\tau)}$$

**Simulate / test with:** scikit-learn, UMAP, t-SNE, FAISS (similarity search), PyTorch Lightning, solo-learn, Hugging Face.

### 9.3 Optimizers and training dynamics

**Key equations**

SGD with momentum:

$$v\leftarrow\beta v+\nabla L,\qquad \theta\leftarrow\theta-\alpha v$$

Adam (first moment $m$, second moment $v$, gradient $g$):

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad \theta_t=\theta_{t-1}-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

Backpropagation for layer $l$ with activation $\phi$:

$$\delta^{(l)}=\big(W^{(l+1)\top}\delta^{(l+1)}\big)\odot\phi'(z^{(l)}),\qquad \frac{\partial L}{\partial W^{(l)}}=\delta^{(l)}a^{(l-1)\top}$$

Batch normalization / layer normalization:

$$\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y=\gamma\hat x+\beta$$

**Decision notes.** Learning rate is the most important hyperparameter; use warmup and a decay schedule. Watch for exploding/vanishing gradients (gradient clipping, residual connections, normalization).

### 9.4 Evaluation and uncertainty

**Key equations**

Confidence interval for a mean over $n$ independent runs:

$$\bar x\pm t_{n-1,\,\alpha/2}\frac{s}{\sqrt n}$$

Calibration (Expected Calibration Error) compares predicted confidence to observed accuracy over bins. Predictive uncertainty methods: ensembles, MC dropout, conformal prediction (distribution-free coverage guarantee):

$$P\big(y\in\mathcal{C}(x)\big)\ge1-\alpha$$

**Simulate / test with:** `rliable`, MAPIE (conformal), `uncertainty-toolbox`, scikit-learn calibration, Evidently, Great Expectations.

---

## 10. Deep learning architectures

### 10.1 Feed-forward, convolutional, and residual networks

**Key equations**

Layer: $h=\phi(Wx+b)$.

Convolution output size (input $n$, kernel $k$, padding $p$, stride $s$):

$$n_{out}=\left\lfloor\frac{n+2p-k}{s}+1\right\rfloor$$

Residual block:

$$y=x+\mathcal{F}(x;\theta)$$

**Architectures:** MLP, CNN (ResNet, EfficientNet, ConvNeXt), U-Net (segmentation), PointNet/PointNet++ (point clouds).

**Simulate / test with:** PyTorch, `torchinfo` (parameter/FLOP counts), TensorBoard, Netron (model viewer), ONNX, TensorRT, `fvcore`/`ptflops`.

### 10.2 Recurrent networks and sequence models

**Key equations**

LSTM gates (forget $f$, input $i$, output $o$):

$$c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad h_t=o_t\odot\tanh(c_t)$$

State-space sequence models (S4, Mamba) use a discretized linear recurrence:

$$h_t=\bar A h_{t-1}+\bar B x_t,\qquad y_t=C h_t$$

### 10.3 Transformers and attention

**What it is.** The architecture behind modern language, vision, and robot-policy models. Every token attends to every other token.

**Key equations**

Scaled dot-product attention:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Multi-head attention concatenates $h$ heads and projects with $W^O$. Positional information is added via sinusoidal, learned, or rotary (RoPE) encodings.

Attention cost is $O(n^2)$ in sequence length $n$, which drives long-context engineering (FlashAttention, KV caching, sparse attention).

**Simulate / test with:** Hugging Face Transformers, PyTorch `nn.Transformer`, nanoGPT, minGPT, FlashAttention, `bertviz` (attention inspection), vLLM.

### 10.4 Generative models

**Key equations**

Variational autoencoder, evidence lower bound (ELBO):

$$\log p(x)\ge\mathbb{E}_{q(z|x)}[\log p(x|z)]-D_{KL}\big(q(z|x)\,\Vert\,p(z)\big)$$

GAN minimax game:

$$\min_G\max_D\ \mathbb{E}_{x}[\log D(x)]+\mathbb{E}_{z}[\log(1-D(G(z)))]$$

Diffusion models: forward noising and the denoising training loss:

$$q(x_t|x_{t-1})=\mathcal{N}\big(\sqrt{1-\beta_t}\,x_{t-1},\beta_tI\big),\qquad \mathcal{L}=\mathbb{E}_{x_0,\epsilon,t}\big[\lVert\epsilon-\epsilon_\theta(x_t,t)\rVert^2\big]$$

Flow matching learns a velocity field $v_\theta(x,t)$ that transports noise to data. Diffusion and flow policies are now common for robot action generation.

**Simulate / test with:** Hugging Face Diffusers, `diffusion_policy` (Chi et al.), LeRobot, PyTorch, ComfyUI (images), torchcfm.

**Decision notes.** Generative policies capture multi-modal behavior (several valid ways to grasp) that a mean-regressing network would average into a bad action.

---

## 11. Reinforcement learning

**What it is.** An agent learns to act by trial and error to maximize cumulative reward. The setting for learning control, locomotion, manipulation, and games.

### 11.1 Markov Decision Processes and value functions

**Key equations**

MDP $(\mathcal{S},\mathcal{A},P,R,\gamma)$. Return and value functions:

$$G_t=\sum_{k=0}^\infty\gamma^k r_{t+k+1},\quad V^\pi(s)=\mathbb{E}_\pi[G_t|s_t=s],\quad Q^\pi(s,a)=\mathbb{E}_\pi[G_t|s_t=s,a_t=a]$$

Bellman expectation and optimality equations:

$$V^\pi(s)=\sum_a\pi(a|s)\sum_{s'}P(s'|s,a)\big[r+\gamma V^\pi(s')\big]$$

$$Q^\star(s,a)=\mathbb{E}\big[r+\gamma\max_{a'}Q^\star(s',a')\big]$$

Advantage function: $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$.

Partial observability (POMDP) adds an observation model and requires memory or a belief state.

**Simulate / test with:** Gymnasium, `Gymnasium-Robotics` (Fetch, AntMaze, Shadow Hand), DeepMind Control Suite, MuJoCo, Brax, PettingZoo, Isaac Lab, ManiSkill, Procgen, Minari (offline datasets).

### 11.2 Value-based methods

**Key equations**

Temporal-difference (TD) learning and Q-learning:

$$V(s)\leftarrow V(s)+\alpha\big[r+\gamma V(s')-V(s)\big]$$

$$Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]$$

Deep Q-Network (DQN) loss with a target network $\theta^-$ and replay buffer:

$$\mathcal{L}(\theta)=\mathbb{E}\Big[\big(r+\gamma\max_{a'}Q_{\theta^-}(s',a')-Q_\theta(s,a)\big)^2\Big]$$

Improvements: Double DQN (reduce overestimation), Dueling networks, Prioritized replay, Rainbow.

**Simulate / test with:** Stable-Baselines3, CleanRL, Tianshou, RLlib, Gymnasium classic control / Atari.

**Decision notes.** DQN-style methods need discrete actions. For continuous control, use actor-critic methods.

### 11.3 Policy-gradient and actor-critic methods

**Key equations**

Policy gradient theorem:

$$\nabla_\theta J(\theta)=\mathbb{E}_{\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a|s)\,A^\pi(s,a)\big]$$

Generalized Advantage Estimation (GAE):

$$\hat A_t=\sum_{l=0}^\infty(\gamma\lambda)^l\delta_{t+l},\qquad \delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$$

**PPO** (clipped surrogate objective, probability ratio $\rho_t=\pi_\theta/\pi_{\theta_{old}}$):

$$L^{CLIP}=\mathbb{E}\big[\min\big(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)\big]$$

**TRPO** constrains each update by KL divergence: $D_{KL}(\pi_{old}\Vert\pi_\theta)\le\delta$.

**DDPG** (deterministic actor $\mu_\theta$, critic $Q_\phi$):

$$\nabla_\theta J=\mathbb{E}\big[\nabla_aQ_\phi(s,a)|_{a=\mu_\theta(s)}\nabla_\theta\mu_\theta(s)\big]$$

**TD3** fixes DDPG's overestimation with twin critics, target-policy smoothing, and delayed actor updates:

$$y=r+\gamma\min_{i=1,2}Q_{\phi_i'}\big(s',\ \mu_{\theta'}(s')+\mathrm{clip}(\epsilon,-c,c)\big)$$

**SAC** (maximum-entropy RL with temperature $\alpha$):

$$J(\pi)=\mathbb{E}\Big[\sum_t r_t+\alpha\,\mathcal{H}\big(\pi(\cdot|s_t)\big)\Big]$$

$$y=r+\gamma\Big(\min_iQ_{\phi_i'}(s',a')-\alpha\log\pi_\theta(a'|s')\Big),\quad a'\sim\pi_\theta(\cdot|s')$$

$$\mathcal{L}_\pi=\mathbb{E}\big[\alpha\log\pi_\theta(a|s)-\min_iQ_{\phi_i}(s,a)\big]$$

**Simulate / test with:** Stable-Baselines3 (PPO, SAC, TD3, DDPG, A2C, HER), CleanRL (single-file references), RLlib, Tianshou, `rsl_rl`, `skrl`, Isaac Lab, MuJoCo Playground, Brax (GPU), `sbx` (JAX).

**Decision notes (choosing an algorithm).**

| Situation | Reasonable first choice |
|---|---|
| Discrete actions, small problem | DQN / PPO |
| Continuous control, sample-limited (real robot, slow sim) | SAC or TD3 |
| Massively parallel GPU simulation | PPO (robust, easy to scale) |
| Sparse reward with goal-conditioned tasks | SAC/TD3 + Hindsight Experience Replay |
| Need safety constraints | Constrained RL / shielding / CBF layer |

### 11.4 Goal-conditioned RL and Hindsight Experience Replay (HER)

**What it is.** Train one policy $\pi(a|s,g)$ for many goals. HER turns failures into successes by relabeling: pretend the goal you actually achieved was the goal you wanted.

**Key equations**

Sparse goal reward:

$$r(s,a,g)=-\mathbb{1}\big[\lVert g_{achieved}-g\rVert>\epsilon\big]$$

HER stores each transition $(s,a,s',g)$ additionally as $(s,a,s',g')$ with $g'$ sampled from goals achieved later in the same episode (strategies: `future`, `final`, `episode`), and recomputes $r(s,a,g')$.

**Simulate / test with:** Gymnasium-Robotics (FetchReach, FetchPush, FetchPickAndPlace, AntMaze), Stable-Baselines3 `HerReplayBuffer`, `panda-gym`, robosuite.

### 11.5 Reward design, exploration, and training diagnostics

**Key equations**

Potential-based reward shaping preserves the optimal policy:

$$F(s,s')=\gamma\Phi(s')-\Phi(s)$$

Exploration: $\epsilon$-greedy, entropy bonuses, intrinsic motivation (curiosity), e.g. prediction-error bonus $r^{int}=\lVert\hat\phi(s')-\phi(s')\rVert^2$.

Constrained MDP for safe RL:

$$\max_\pi J_R(\pi)\quad\text{s.t.}\quad J_C(\pi)\le d$$

**Diagnostics to log every run:** episode return, success rate, episode length, Q-value scale, policy entropy, KL divergence (PPO), critic loss, gradient norm, action saturation, and value-estimate overestimation.

**Simulate / test with:** Weights & Biases, TensorBoard, `rliable` (aggregate metrics with confidence intervals, interquartile mean), RL Zoo (tuned hyperparameters), Optuna.

**Decision notes.** RL results have high variance across seeds; use at least 5 and report the spread. Reward hacking (the agent exploits a loophole) is the default outcome of a careless reward; inspect rollouts visually.

### 11.6 Multi-agent and hierarchical RL

**Key concepts and equations**

Decentralized POMDP (Dec-POMDP); centralized training with decentralized execution (CTDE).

QMIX monotonic value factorization:

$$Q_{tot}=g\big(Q_1,\dots,Q_n;s\big),\qquad \frac{\partial Q_{tot}}{\partial Q_i}\ge0$$

Options framework for hierarchy: a high-level policy chooses skills (options), a low-level policy executes them.

**Simulate / test with:** PettingZoo, VMAS, SMAC/SMACv2, MAPPO / EPyMARL, RLlib multi-agent, Isaac Lab multi-agent, Google Research Football.

---

## 12. Imitation, offline, and model-based learning

### 12.1 Imitation learning

**What it is.** Learn from demonstrations instead of reward. Often the fastest route to a working manipulation skill.

**Key equations**

Behavior cloning (BC):

$$\mathcal{L}_{BC}(\theta)=\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[\lVert\pi_\theta(s)-a\rVert^2\big]$$

BC suffers compounding error (error grows $O(T^2)$ with horizon $T$). DAgger fixes distribution shift by letting the expert relabel states the learner visits.

GAIL matches the learner's state-action distribution to the expert's via an adversarial discriminator. Inverse RL recovers a reward function from demonstrations.

**Modern policies:** ACT (action chunking transformer), Diffusion Policy, VQ-BeT, Octo.

**Simulate / test with:** LeRobot, robomimic, robosuite, ALOHA / Mobile ALOHA datasets, RoboMimic, Open X-Embodiment, `imitation` library, teleoperation rigs (GELLO, Spacemouse, VR).

### 12.2 Offline RL

**What it is.** Learn a policy from a fixed dataset with no further environment interaction. Useful when exploring is expensive or dangerous.

**Key equations**

The core problem is out-of-distribution actions causing value overestimation. Conservative Q-Learning (CQL) adds a penalty:

$$\min_Q\ \alpha\Big(\mathbb{E}_{s}\big[\log\!\textstyle\sum_a\exp Q(s,a)\big]-\mathbb{E}_{(s,a)\sim\mathcal{D}}[Q(s,a)]\Big)+\tfrac12\mathcal{L}_{TD}$$

Other methods: IQL, TD3+BC, AWAC, Decision Transformer (RL as sequence modeling).

**Simulate / test with:** Minari, D4RL (including AntMaze, Adroit, Franka Kitchen), CORL (clean offline RL implementations), d3rlpy.

### 12.3 Model-based RL and world models

**What it is.** Learn a dynamics model $\hat P(s'|s,a)$ and use it for planning or for generating synthetic experience. Greatly improves sample efficiency.

**Key equations**

Model learning:

$$\min_\phi\ \mathbb{E}_{(s,a,s')\sim\mathcal{D}}\big[-\log\hat P_\phi(s'|s,a)\big]$$

Planning with the model, e.g. random shooting / CEM / MPPI over action sequences:

$$a_{0:H-1}^\star=\arg\max\sum_{t=0}^{H-1}\gamma^t\,\hat r(\hat s_t,a_t)$$

MPPI weights sampled trajectories by $\exp(-S_k/\lambda)$, where $S_k$ is trajectory cost.

**Algorithms:** PETS, MBPO, Dreamer (v1-v3), TD-MPC2, MuZero.

**Simulate / test with:** DreamerV3, TD-MPC2, `mbrl-lib`, MuJoCo MPC, Isaac Lab, DMC.

**Decision notes.** Model bias is the risk: planners exploit model errors. Use ensembles to estimate model uncertainty and short rollouts.

### 12.4 Sim-to-real transfer

**What it is.** Train in simulation, deploy on hardware. The "reality gap" comes from unmodeled dynamics, sensor noise, latency, and visuals.

**Key equations**

Domain randomization trains over a distribution of simulator parameters $\xi$:

$$\max_\theta\ \mathbb{E}_{\xi\sim p(\xi)}\ \mathbb{E}_{\tau\sim\pi_\theta,\ \text{sim}(\xi)}\Big[\sum_tr_t\Big]$$

Randomize mass, friction, motor strength, latency, sensor noise, lighting, textures, and camera pose. Other tools: system identification, residual/adaptive policies (RMA), teacher-student distillation, real-to-sim scene reconstruction.

**Simulate / test with:** Isaac Lab, MuJoCo Playground, ManiSkill, Genesis, `legged_gym`, domain-randomization wrappers, Gazebo/Ignition for ROS-in-the-loop, hardware-in-the-loop rigs.

**Decision notes.** Validate with a progression: simulation, then simulation with injected disturbances, then hardware on a safe stand/tether, then constrained environment, then field. Define go/no-go thresholds in advance.

---

## 13. Large language models, VLMs, and robot foundation models

### 13.1 Language models

**What it is.** Neural networks (mostly transformers) trained to predict the next token, then adapted to follow instructions and use tools.

**Key equations**

Autoregressive factorization and the training loss:

$$p(x_{1:T})=\prod_{t=1}^Tp(x_t\mid x_{<t}),\qquad \mathcal{L}=-\sum_t\log p_\theta(x_t\mid x_{<t})$$

Perplexity:

$$\mathrm{PPL}=\exp\!\Big(-\frac1T\sum_t\log p(x_t\mid x_{<t})\Big)$$

Sampling with temperature $T_{emp}$, top-$k$, or top-$p$:

$$p_i=\frac{\exp(z_i/T_{emp})}{\sum_j\exp(z_j/T_{emp})}$$

Scaling laws (loss as a function of parameters $N$ and tokens $D$; Chinchilla-style form):

$$L(N,D)=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta}$$

Rough compute for training: $C\approx6ND$ FLOPs.

**Simulate / test with:** Hugging Face Transformers, vLLM, llama.cpp, Ollama, TGI, LM Evaluation Harness, HELM, OpenAI Evals / Inspect (evals), `lighteval`.

### 13.2 Adapting models: fine-tuning, alignment, retrieval

**Key equations**

LoRA (low-rank adaptation; rank $r\ll d$):

$$W'=W+\frac{\alpha}{r}BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k}$$

Reward model from human preferences (Bradley-Terry):

$$P(y_w\succ y_l)=\sigma\big(r(y_w)-r(y_l)\big)$$

RLHF objective (reward with KL penalty to a reference policy):

$$\max_\pi\ \mathbb{E}\big[r(x,y)\big]-\beta\,D_{KL}\big(\pi\Vert\pi_{ref}\big)$$

Direct Preference Optimization (DPO), no separate reward model:

$$\mathcal{L}_{DPO}=-\mathbb{E}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big)\Big]$$

Retrieval-augmented generation (RAG): embed query and documents, retrieve top-$k$ by cosine similarity, and condition generation on them:

$$\mathrm{sim}(q,d)=\frac{q\cdot d}{\lVert q\rVert\lVert d\rVert}$$

**Simulate / test with:** Hugging Face PEFT / TRL / Axolotl / Unsloth, LangChain / LangGraph, LlamaIndex, FAISS, Chroma, pgvector, Ragas (RAG evals), promptfoo.

**Decision notes (prompting vs RAG vs fine-tuning).**

| Need | Start with |
|---|---|
| Change format or behavior quickly | Prompting, few-shot examples |
| Answers must reflect private or changing facts | RAG |
| Consistent style, domain behavior, or latency/cost reduction at scale | Fine-tuning (LoRA) |
| Hard correctness or safety guarantees | Don't rely on the model alone: add verification, rules, and human review |

### 13.3 Agents and tool use

**What it is.** An LLM in a loop: observe, reason, call a tool, observe the result, repeat (the ReAct pattern). Tools can be code execution, search, databases, or robot skill APIs.

**Key concepts:** function/tool calling, planning and decomposition, memory, self-critique, multi-agent orchestration, guardrails and permissions.

**Key equation for grounding language in robot skills (SayCan).** Choose the skill $\pi_i$ maximizing language relevance times physical feasibility:

$$\pi^\star=\arg\max_i\ p_{LLM}(\ell_{\pi_i}\mid\text{instruction})\cdot V^{\pi_i}(s)$$

**Simulate / test with:** LangGraph, OpenAI Agents SDK, Anthropic SDK / Model Context Protocol (MCP), AutoGen, CrewAI, SWE-bench / AgentBench / WebArena (agent evals), ROS 2 action-server wrappers, `ros-mcp-server`.

**Decision notes.** Agents compound errors across steps. Constrain tool permissions, log every action, add timeouts and budgets, and require human approval for irreversible actions.

### 13.4 Vision-language models and Vision-Language-Action (VLA) models

**What it is.** VLMs (CLIP, SigLIP, LLaVA, PaliGemma, Qwen-VL, Gemini, Claude) answer questions about images. VLAs go further and output robot actions directly from images plus a language instruction.

**Key equations**

CLIP contrastive objective (InfoNCE over image-text pairs, see 9.2). VLA policy:

$$a_{t:t+H}\sim\pi_\theta(\,\cdot\mid o_t,\ \ell\,)$$

Actions are either tokenized (RT-2, OpenVLA) or generated with a diffusion / flow head (pi-0, Octo-style).

**Models and datasets to know:** RT-1/RT-2, Octo, OpenVLA, pi-0 family, Gemini Robotics, GR00T N-series, Open X-Embodiment, DROID, Bridge V2, LIBERO benchmark.

**Simulate / test with:** LeRobot, Open X-Embodiment tooling, SimplerEnv (sim eval of real-robot policies), LIBERO, ManiSkill, RLBench, Isaac Lab, Genesis.

**Decision notes.** Foundation-model policies generalize across tasks but are slower, heavier, and less predictable than classical controllers. A common robust design: foundation model for high-level reasoning and goal selection, classical or learned low-level controller with hard safety limits for execution.

---

## 14. Simulation platforms and sim-to-real

### 14.1 Choosing a simulator

| Simulator | Strengths | Typical use |
|---|---|---|
| **Gazebo (Harmonic / Ionic)** | Tight ROS 2 integration, sensors, open source | General mobile robots, ROS pipelines |
| **MuJoCo / MJX / MuJoCo Warp** | Fast, accurate contact dynamics, open source, GPU variants | RL, manipulation, locomotion research |
| **NVIDIA Isaac Sim / Isaac Lab** | GPU physics, photoreal rendering, massive parallelism, synthetic data | Large-scale RL, vision, digital twins |
| **Genesis** | Very fast GPU-parallel multi-physics | Locomotion, manipulation RL |
| **PyBullet / Bullet** | Easy Python API, lightweight | Education, prototyping |
| **Drake** | Rigorous multibody + optimization + control tooling | Model-based control, verification |
| **Webots** | Easy setup, many built-in robots, cross-platform | Education, multi-robot, competitions |
| **CoppeliaSim** | Flexible scene building, many language APIs | Industrial and research prototyping |
| **CARLA / BeamNG** | Driving scenarios, sensors, traffic | Autonomous driving |
| **PX4 / ArduPilot SITL** | Flight-stack-in-the-loop with Gazebo or jMAVSim | UAV development |
| **Habitat / AI2-THOR / iGibson / BEHAVIOR** | Photoreal indoor scenes | Embodied AI, navigation, household tasks |
| **ManiSkill / robosuite / RLBench / Meta-World / LIBERO** | Manipulation benchmarks | Manipulation learning and evaluation |
| **Brax / MJX / Genesis** | Differentiable or JAX-based, GPU-native | Very fast RL, differentiable physics |
| **Simulink / Simscape** | Control design, block diagrams | Control and mechatronics |
| **Unity / Unreal (ML-Agents, robotics packages)** | Rendering fidelity, game tooling | Vision, HRI, VR |

### 14.2 Simulation fidelity and its limits

**Key equations**

Time step and stability: explicit integrators require $\Delta t$ below a stability limit, roughly $\Delta t<2/\omega_{max}$ for the fastest dynamics.

Contact models: complementarity conditions $0\le\lambda\perp\phi(q)\ge0$ (non-penetration), plus Coulomb friction. Simulators differ in how they relax these (soft contact in MuJoCo, rigid-body LCP in Bullet/Drake, PGS/TGS solvers in PhysX).

Quantifying the reality gap on a metric $M$ (e.g., task success or tracking error):

$$\text{gap}=\big\lvert M_{sim}-M_{real}\big\rvert$$

**Practical checklist**

- Fix random seeds and log simulator version, timestep, and solver settings.
- Verify physics against a simple known case (pendulum energy conservation, free-fall, a sliding block).
- Calibrate with real data (system identification) before trusting quantitative results.
- Inject sensor noise, latency, and dropouts.
- Test in simulation at scale (thousands of randomized scenarios) to find rare failures.

### 14.3 Testing methodology

| Level | What it tests | Tools |
|---|---|---|
| Unit tests | Math, kinematics, parsers | `pytest`, GoogleTest, `colcon test` |
| Component tests | One node/algorithm with recorded data | rosbag2 replay, `ros2 bag`, Foxglove, PlotJuggler |
| Software-in-the-loop (SIL) | Full stack against a simulator | Gazebo, Isaac Sim, MuJoCo, CARLA |
| Hardware-in-the-loop (HIL) | Real controllers, simulated plant | dSPACE, Speedgoat, PX4 HIL, custom rigs |
| Scenario-based testing | Edge cases and safety scenarios | Scenic, OpenSCENARIO, CARLA ScenarioRunner, property-based testing (Hypothesis) |
| Closed-course / lab | Real hardware, controlled risk | Safety tethers, e-stops, geofences |
| Field trials | Real conditions | Staged rollout, shadow mode, fleet monitoring |

---

## 15. Software stack and middleware

### 15.1 ROS 2 (Robot Operating System 2)

**What it is.** The de facto open-source robotics middleware: publish/subscribe messaging, services, actions, parameters, lifecycle nodes, tooling, and a large package ecosystem.

**Core concepts:** nodes, topics, services, actions, parameters, TF2 (coordinate-frame tree), URDF/Xacro (robot description), launch files, QoS policies (reliability, durability, deadline), DDS transport (Fast DDS, Cyclone DDS, Zenoh).

**Key packages:** Nav2 (navigation), MoveIt 2 (manipulation), `ros2_control` (hardware abstraction and controllers), `robot_localization`, `slam_toolbox`, `image_pipeline`, `tf2`, `rosbag2`, `micro-ROS` (microcontrollers), `ros2_tracing`.

**Tools:** RViz2, Foxglove, PlotJuggler, `rqt`, `ros2 doctor`, `colcon`, Docker/devcontainers, Gazebo, Isaac ROS.

**Decision notes.** Pin the ROS 2 distribution (LTS releases such as Humble, Jazzy) for long-lived projects. Watch end-to-end latency, QoS mismatches, and executor/threading behavior; real-time loops belong in `ros2_control` or on a microcontroller, not in a generic callback.

### 15.2 Languages, compute, and deployment

| Layer | Common choices |
|---|---|
| Real-time control | C/C++, Rust, PREEMPT_RT Linux, RTOS (Zephyr, FreeRTOS) |
| Perception/ML | Python + PyTorch, C++ with TensorRT/ONNX Runtime |
| Prototyping | Python, MATLAB, Julia |
| Embedded compute | NVIDIA Jetson, Raspberry Pi, STM32/ESP32 (micro-ROS), Intel NUC, Coral TPU |
| Packaging | Docker, Nix, `conda`/`uv`, `rosdep` |
| Fleet and data | MQTT, gRPC, Foxglove/Rerun, MLflow, DVC, cloud storage |

**Deployment-ready checklist.** Watchdogs, heartbeat monitoring, safe stop on lost comms, over-the-air update with rollback, structured logging, and a recorded-data pipeline for debugging.

---

## 16. Safety, verification, and standards

### 16.1 Safety engineering concepts

**Key equations**

Risk as probability times severity (a ranking tool, not a precise number):

$$\text{Risk}=P(\text{hazard})\times\text{Severity}$$

Reliability and availability:

$$R(t)=e^{-\lambda t},\quad \mathrm{MTBF}=\frac1\lambda,\quad A=\frac{\mathrm{MTBF}}{\mathrm{MTBF}+\mathrm{MTTR}}$$

Stopping distance for speed-and-separation monitoring (reaction time $t_r$, deceleration $a$):

$$d_{stop}=v\,t_r+\frac{v^2}{2a}$$

**Methods:** HAZOP, FMEA/FMECA, fault-tree analysis, STPA, safety cases, operational design domain (ODD) definition, redundancy, watchdogs, safe-state design, runtime monitors and shields.

**Tools:** Scenic, CARLA ScenarioRunner, Frama-C, TLA+, UPPAAL, Isabelle, `CBMC`, Simulink Design Verifier, `RTAMT` (signal temporal logic monitoring), `safe-control-gym`.

### 16.2 Standards and regulation (verify the current edition for your jurisdiction)

| Area | Examples |
|---|---|
| Industrial robots | ISO 10218-1/-2, ANSI/A3 R15.06 |
| Collaborative robots | ISO/TS 15066 |
| Service and personal-care robots | ISO 13482 |
| Mobile robots / AGVs | ISO 3691-4, ANSI/A3 R15.08 |
| Functional safety (general) | IEC 61508 |
| Automotive | ISO 26262 (functional safety), ISO 21448 (SOTIF) |
| Autonomous product safety cases | UL 4600 |
| AI risk management | NIST AI RMF, ISO/IEC 42001 |
| AI regulation | EU AI Act (risk-tiered obligations) |
| Drones | FAA Part 107 (US), EASA rules (EU) |

This is orientation, not legal advice. Consult a qualified safety engineer or counsel for certification.

### 16.3 Responsible AI

Check for dataset bias and coverage gaps, privacy (cameras and microphones on robots capture people), transparency about autonomy level, human oversight for high-stakes decisions, security (authentication, signed updates, network isolation), and misuse potential (dual-use risk).

---

## 17. Decision frameworks

This section turns the concepts above into decisions.

### 17.1 Frame the problem before choosing technology

1. **Task and success metric.** What exactly must happen, how fast, how reliably? (e.g., "pick 99.5% of items at 600 picks/hour.")
2. **Operating domain (ODD).** Environment, lighting, floor, weather, people nearby, edge cases.
3. **Constraints.** Safety, cost, power, compute, latency, regulatory, maintenance.
4. **Failure consequence.** What is the worst realistic outcome? This sets the rigor required.
5. **Baseline.** What does a human or a simple rule-based system achieve today?

### 17.2 Which approach fits?

| Problem | Classical approach | Learning-based approach | Prefer when |
|---|---|---|---|
| Joint-level motor control | PID, LQR, MPC | RL residuals | Classical almost always; model is known |
| Navigation in mapped space | A*/Nav2 + EKF/AMCL | Learned local planners | Classical unless crowds/semantics dominate |
| Manipulation in structured cell | IK + motion planning + force control | Imitation / diffusion policy | Classical if parts and poses are fixed; learned if variation is high |
| Contact-rich, variable manipulation | Hard to model | Imitation + RL fine-tuning | Learning, with human demos |
| Legged locomotion on rough terrain | Whole-body MPC | RL in sim + sim-to-real | RL currently leads on robustness; MPC for interpretability |
| Object detection | Hand-crafted features | Deep detector | Deep learning, unless tiny/embedded and constrained |
| Language instructions | State machines | LLM/VLM planner + skills | LLM for flexibility; add verification and fallbacks |
| Safety-critical decisions | Verified logic, rules | Learned + shield/monitor | Verified logic wraps any learned component |

**Rule of thumb:** use the simplest method that meets the metric and can be verified. Add learning where variation or perception complexity defeats hand-engineering, and wrap it with deterministic safety.

### 17.3 Quantitative decision tools

**How many trials do I need?** To claim reliability $R$ with confidence $C$ after $n$ trials with zero failures:

$$n\ge\frac{\ln(1-C)}{\ln R}\qquad\text{e.g., } R=0.99,\ C=0.95\Rightarrow n\approx299$$

Rule of three: zero failures in $n$ trials gives a 95% upper bound of about $3/n$ on the failure rate.

**Success-rate confidence interval (Wilson):**

$$\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}$$

**Comparing two methods:** use paired tests across the same seeds/scenarios, report effect size and interval, and correct for multiple comparisons. For RL, use interquartile mean and bootstrap intervals (`rliable`).

**Return on investment:**

$$\text{Payback}=\frac{\text{Capital}+\text{Integration}}{\text{Annual savings}-\text{Annual operating cost}},\qquad \text{TCO}=\text{Capex}+\sum_t\frac{\text{Opex}_t}{(1+r)^t}$$

Include integration, safety certification, downtime, spares, training, and maintenance, which commonly exceed hardware cost.

**Expected value under uncertainty:** $\mathbb{E}[\text{value}]=\sum_ip_iv_i$; compare options by expected value and by worst case.

### 17.4 Build, buy, or open source?

| Factor | Build | Buy / integrate |
|---|---|---|
| Differentiating capability | Build | Buy commodity parts |
| Time to market | Slower | Faster |
| Control and customization | High | Limited by vendor |
| Support and certification burden | Yours | Often shared with vendor |
| Lock-in risk | Low | Evaluate exit options |

For open-source components, check license (permissive vs copyleft), release cadence, maintainers, issue backlog, and whether you can fund or contribute fixes.

### 17.5 Readiness gates (adapted from technology readiness levels)

| Stage | Evidence required |
|---|---|
| Concept | Problem, metric, and baseline defined |
| Simulation proof | Meets metric across randomized scenarios with confidence interval |
| Bench / lab prototype | Meets metric on real hardware in controlled setting |
| Integrated pilot | Meets metric in representative environment; failures logged and categorized |
| Limited deployment | Monitoring, rollback, support, and safety case in place |
| Scaled operation | Fleet metrics stable; maintenance and update process proven |

### 17.6 Debugging playbook

| Symptom | First suspects |
|---|---|
| Robot oscillates | Gain too high, delay, derivative noise, saturation |
| Robot drifts | Odometry/IMU bias, bad calibration, no loop closure |
| Estimator diverges | Wrong $Q/R$, frame/unit mismatch, time sync, bad covariance |
| Planner fails or is slow | Inflated obstacles, narrow passages, bad heuristic, collision-checking cost |
| RL agent doesn't learn | Reward scale, observation normalization, learning rate, exploration, action bounds, bug in env reset |
| RL works in sim, fails on robot | Latency, unmodeled friction, observation mismatch, insufficient randomization |
| Perception fails in field | Distribution shift, lighting, motion blur, sensor placement |
| LLM agent behaves badly | Ambiguous tools, missing context, no verification step, excessive autonomy |

Common culprit across all of them: **frames, units, and time stamps.** Check TF trees, radians vs degrees, and synchronized clocks first.

---

## 18. Learning path and references

### 18.1 Suggested path

1. **Math:** linear algebra, probability, optimization (sections 1.x).
2. **Robot basics:** kinematics, dynamics, PID/LQR in a simulator (sections 2-3).
3. **Estimation and perception:** Kalman filter, camera geometry, a detector (sections 4-5).
4. **Planning and navigation:** A*, RRT, Nav2 on a simulated TurtleBot (sections 6-7).
5. **ML and deep learning:** train a classifier, then a small transformer (sections 9-10).
6. **RL:** implement Q-learning, then run PPO and SAC on MuJoCo/Gymnasium tasks, then goal-conditioned HER (section 11).
7. **Imitation and foundation models:** LeRobot, a diffusion policy, a VLA (sections 12-13).
8. **Systems:** ROS 2, deployment, safety, testing (sections 14-17).

### 18.2 Books

- *Probabilistic Robotics* (Thrun, Burgard, Fox)
- *Modern Robotics* (Lynch & Park; free online with a Python library)
- *Robotics, Vision and Control* (Corke)
- *Planning Algorithms* (LaValle; free online)
- *Underactuated Robotics* (Tedrake; free online)
- *Reinforcement Learning: An Introduction* (Sutton & Barto; free online)
- *Deep Learning* (Goodfellow, Bengio, Courville)
- *Probabilistic Machine Learning* (Murphy)
- *Multiple View Geometry in Computer Vision* (Hartley & Zisserman)
- *Feedback Systems* (Astrom & Murray; free online)
- *State Estimation for Robotics* (Barfoot; free online)
- *Convex Optimization* (Boyd & Vandenberghe; free online)

### 18.3 Courses and hands-on resources

- OpenAI Spinning Up in Deep RL; Hugging Face Deep RL Course; Berkeley CS 285 (Deep RL)
- Stanford CS229 / CS231n / CS224N; MIT 6.4210 (Robotic Manipulation) and Underactuated Robotics
- ROS 2 documentation and Nav2/MoveIt 2 tutorials; The Construct; Articulated Robotics (YouTube)
- Hugging Face LeRobot tutorials; MuJoCo documentation; Isaac Lab documentation
- PythonRobotics (GitHub): readable reference implementations of many algorithms in this handbook
- Papers With Code, arXiv `cs.RO`, `cs.LG`, `cs.AI`; conferences: ICRA, IROS, RSS, CoRL, NeurIPS, ICML, ICLR, CVPR

### 18.4 Benchmarks and datasets

KITTI, nuScenes, Waymo Open Dataset (driving); EuRoC, TUM-RGBD, Hilti (SLAM); COCO, ImageNet (vision); D4RL, Minari, RoboMimic, Open X-Embodiment, DROID, Bridge V2 (robot learning); Meta-World, LIBERO, ManiSkill, RLBench (manipulation); MMLU, GPQA, SWE-bench (language/agents).

---

## 19. Glossary

| Term | Meaning |
|---|---|
| **ATE / RPE** | Absolute Trajectory Error / Relative Pose Error: SLAM accuracy metrics |
| **Bellman equation** | Recursive relationship defining value functions in RL |
| **C-space** | Configuration space: all possible robot configurations |
| **DoF** | Degrees of freedom |
| **Domain randomization** | Varying simulator parameters during training to improve transfer |
| **EKF / UKF** | Extended / Unscented Kalman Filter |
| **FK / IK** | Forward / Inverse kinematics |
| **HER** | Hindsight Experience Replay |
| **Jacobian** | Matrix of partial derivatives mapping joint rates to task-space velocity (or any input-output sensitivity) |
| **LQR / MPC** | Linear-Quadratic Regulator / Model Predictive Control |
| **MDP / POMDP** | (Partially observable) Markov Decision Process |
| **ODD** | Operational Design Domain: conditions a system is designed to handle |
| **On-policy / off-policy** | Learns from data of the current policy / from any data (replay buffer) |
| **PID** | Proportional-Integral-Derivative control |
| **RAG** | Retrieval-Augmented Generation |
| **RLHF / DPO** | Reinforcement Learning from Human Feedback / Direct Preference Optimization |
| **SE(3) / SO(3)** | Groups of 3D rigid transforms / 3D rotations |
| **Sim-to-real** | Transferring a policy trained in simulation to hardware |
| **SLAM** | Simultaneous Localization and Mapping |
| **SITL / HIL** | Software / Hardware-in-the-loop testing |
| **TD learning** | Temporal-difference learning: updating estimates from other estimates |
| **URDF** | Unified Robot Description Format (XML robot model) |
| **VLA** | Vision-Language-Action model |

---

## Contributing and maintenance

Pull requests are welcome: corrections to equations, new concepts, better simulation/test tool suggestions, and updated links. When adding a concept, follow the four-part pattern (What it is, Key equations, Simulate / test with, Decision notes) and keep tool names generic enough to survive version changes.

## License

Choose a license for this repository (for example MIT for code snippets and CC BY 4.0 for the written content) and add a `LICENSE` file.
