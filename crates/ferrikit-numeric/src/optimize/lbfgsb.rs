//! Bound-constrained minimization, as `scipy.optimize.minimize` with
//! `method="L-BFGS-B"` and `jac=True`.
//!
//! This is a port of the L-BFGS-B 3.0 code of SciPy 1.18.1
//! (`scipy/optimize/src/lbfgsb.c`) and of its Python driver
//! (`_minimize_lbfgsb`). The reverse communication of the C code is kept:
//! [`Lbfgsb::mainlb`] returns to the driver whenever it needs the function
//! and gradient, or after each iteration, as `setulb` does. Variables are
//! named and operations ordered as in the C code, so that both take the same
//! steps; values agree within rounding, because the BLAS and LAPACK kernels
//! that SciPy calls sum in a CPU-dependent order.
//!
//! L-BFGS-B 3.0 is by Ciyou Zhu, Richard Byrd, Jorge Nocedal and Jose Luis
//! Morales. Its authors ask that work using it quote at least one of:
//!
//! - R. H. Byrd, P. Lu and J. Nocedal. A Limited Memory Algorithm for Bound
//!   Constrained Optimization, (1995), SIAM Journal on Scientific and
//!   Statistical Computing, 16, 5, pp. 1190-1208.
//! - C. Zhu, R. H. Byrd and J. Nocedal. L-BFGS-B: Algorithm 778: L-BFGS-B,
//!   FORTRAN routines for large scale bound constrained optimization (1997),
//!   ACM Transactions on Mathematical Software, 23, 4, pp. 550 - 560.
//! - J.L. Morales and J. Nocedal. L-BFGS-B: Remark on Algorithm 778:
//!   L-BFGS-B, FORTRAN routines for large scale bound constrained
//!   optimization (2011), ACM Transactions on Mathematical Software, 38, 1.
//!
//! The licenses of L-BFGS-B, SciPy, its Python wrapper and LAPACK are
//! reproduced in `THIRD_PARTY_LICENSES` at the root of the repository.

// Index loops follow the C code, which indexes several arrays at once.
#![allow(clippy::needless_range_loop)]

use ferrikit_core::{Error, Float, Result};

const EPSMACH: f64 = 2.220_446_049_250_313e-16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    Start,
    NewX,
    Restart,
    Fg,
    Convergence,
    Stop,
    Warning,
    Error,
    Abnormal,
}

impl Task {
    fn as_str(self) -> &'static str {
        match self {
            Self::Start => "START",
            Self::NewX => "NEW_X",
            Self::Restart => "RESTART",
            Self::Fg => "FG",
            Self::Convergence => "CONVERGENCE",
            Self::Stop => "STOP",
            Self::Warning => "WARNING",
            Self::Error => "ERROR",
            Self::Abnormal => "ABNORMAL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskMsg {
    NoMsg,
    FgStart,
    FgLnsrch,
    ConvGrad,
    ConvF,
    StopIter,
    StopItercount,
    WarnRound,
    WarnStpmax,
    WarnStpmin,
    WarnXtol,
    ErrorNofeas,
    ErrorFactr,
    ErrorFtol,
    ErrorGtol,
    ErrorXtol,
    ErrorStp1,
    ErrorStp2,
    ErrorStpmin,
    ErrorStpmax,
    ErrorInitg,
    ErrorM,
    ErrorN,
    ErrorNbd,
}

impl TaskMsg {
    /// The messages of `task_messages` in `_lbfgsb_py.py`.
    fn as_str(self) -> &'static str {
        match self {
            Self::NoMsg | Self::FgStart | Self::FgLnsrch => "",
            Self::ConvGrad => "NORM OF PROJECTED GRADIENT <= PGTOL",
            Self::ConvF => "RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
            Self::StopIter => "TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
            Self::StopItercount => "TOTAL NO. OF ITERATIONS REACHED LIMIT",
            Self::WarnRound => "ROUNDING ERRORS PREVENT PROGRESS",
            Self::WarnStpmax => "STP = STPMAX",
            Self::WarnStpmin => "STP = STPMIN",
            Self::WarnXtol => "XTOL TEST SATISFIED",
            Self::ErrorNofeas => "NO FEASIBLE SOLUTION",
            Self::ErrorFactr => "FACTR < 0",
            Self::ErrorFtol => "FTOL < 0",
            Self::ErrorGtol => "GTOL < 0",
            Self::ErrorXtol => "XTOL < 0",
            Self::ErrorStp1 => "STP < STPMIN",
            Self::ErrorStp2 => "STP > STPMAX",
            Self::ErrorStpmin => "STPMIN < 0",
            Self::ErrorStpmax => "STPMAX < STPMIN",
            Self::ErrorInitg => "INITIAL G >= 0",
            Self::ErrorM => "M <= 0",
            Self::ErrorN => "N <= 0",
            Self::ErrorNbd => "INVALID NBD",
        }
    }
}

/// Where `mainlb` resumes after returning to the driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Resume {
    LoopTop,
    Line666,
    Line777,
}

// Level 1 BLAS and the LAPACK routines of the C code. Matrices are stored
// column-major with a leading dimension, as in Fortran.

fn ddot(n: usize, x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += x[i] * y[i];
    }
    sum
}

fn dnrm2(x: &[f64]) -> f64 {
    let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    if (1e-150..=1e150).contains(&scale) {
        return x.iter().map(|v| v * v).sum::<f64>().sqrt();
    }
    scale
        * x.iter()
            .map(|v| (v / scale) * (v / scale))
            .sum::<f64>()
            .sqrt()
}

/// `dpotf2` with `uplo="U"`: Cholesky factor `U` with `A = U^T U` in the
/// upper triangle of `a[offset..]`. Returns LAPACK's `info`.
fn dpotrf_upper(a: &mut [f64], offset: usize, n: usize, lda: usize) -> i64 {
    let at = |i: usize, j: usize| offset + i + lda * j;
    for j in 0..n {
        let mut dot = 0.0;
        for k in 0..j {
            dot += a[at(k, j)] * a[at(k, j)];
        }
        let ajj = a[at(j, j)] - dot;
        if ajj <= 0.0 || ajj.is_nan() {
            a[at(j, j)] = ajj;
            return j as i64 + 1;
        }
        let ajj = ajj.sqrt();
        a[at(j, j)] = ajj;
        let reciprocal = 1.0 / ajj;
        for i in j + 1..n {
            let mut dot = 0.0;
            for k in 0..j {
                dot += a[at(k, j)] * a[at(k, i)];
            }
            a[at(j, i)] = (a[at(j, i)] - dot) * reciprocal;
        }
    }
    0
}

/// `dtrtrs` with `uplo="U"` and `diag="N"`: solves `U^T X = B` (`transpose`)
/// or `U X = B` in place for `nrhs` columns of `b[b_offset..]`.
#[allow(clippy::too_many_arguments)]
fn dtrtrs_upper(
    transpose: bool,
    n: usize,
    nrhs: usize,
    a: &[f64],
    a_offset: usize,
    lda: usize,
    b: &mut [f64],
    b_offset: usize,
    ldb: usize,
) -> i64 {
    let at = |i: usize, j: usize| a_offset + i + lda * j;
    for i in 0..n {
        if a[at(i, i)] == 0.0 {
            return i as i64 + 1;
        }
    }
    for j in 0..nrhs {
        let column = b_offset + ldb * j;
        if transpose {
            for i in 0..n {
                let mut temp = b[column + i];
                for k in 0..i {
                    temp -= a[at(k, i)] * b[column + k];
                }
                b[column + i] = temp / a[at(i, i)];
            }
        } else {
            for k in (0..n).rev() {
                if b[column + k] != 0.0 {
                    b[column + k] /= a[at(k, k)];
                    let value = b[column + k];
                    for i in 0..k {
                        b[column + i] -= value * a[at(i, k)];
                    }
                }
            }
        }
    }
    0
}

/// Variables of `dcsrch` kept between calls.
#[derive(Debug, Clone, Default)]
struct LineSearch {
    brackt: bool,
    stage: i64,
    ginit: f64,
    gtest: f64,
    gx: f64,
    gy: f64,
    finit: f64,
    fx: f64,
    fy: f64,
    stx: f64,
    sty: f64,
    stmin: f64,
    stmax: f64,
    width: f64,
    width1: f64,
}

/// The state of `mainlb` and its work arrays.
#[derive(Debug, Clone)]
struct Lbfgsb {
    n: usize,
    m: usize,
    l: Vec<f64>,
    u: Vec<f64>,
    nbd: Vec<i64>,
    factr: f64,
    pgtol: f64,
    maxls: i64,
    task: Task,
    task_msg: TaskMsg,
    ln_task: Task,
    ln_task_msg: TaskMsg,
    resume: Resume,
    // Work arrays.
    ws: Vec<f64>,
    wy: Vec<f64>,
    sy: Vec<f64>,
    ss: Vec<f64>,
    wt: Vec<f64>,
    wn: Vec<f64>,
    snd: Vec<f64>,
    z: Vec<f64>,
    r: Vec<f64>,
    d: Vec<f64>,
    t: Vec<f64>,
    xp: Vec<f64>,
    wa: Vec<f64>,
    index: Vec<i64>,
    iwhere: Vec<i64>,
    indx2: Vec<i64>,
    // Saved scalars.
    prjctd: bool,
    cnstnd: bool,
    boxed: bool,
    updatd: bool,
    nintol: i64,
    iback: i64,
    nskip: i64,
    head: i64,
    col: i64,
    itail: i64,
    iter: i64,
    iupdat: i64,
    nseg: i64,
    nfgv: i64,
    info: i64,
    ifun: i64,
    iword: i64,
    nfree: i64,
    nact: i64,
    ileave: i64,
    nenter: i64,
    theta: f64,
    fold: f64,
    tol: f64,
    dnorm: f64,
    gd: f64,
    stpmx: f64,
    sbgnrm: f64,
    stp: f64,
    gdold: f64,
    dtd: f64,
    search: LineSearch,
}

impl Lbfgsb {
    fn new(
        m: usize,
        l: Vec<f64>,
        u: Vec<f64>,
        nbd: Vec<i64>,
        factr: f64,
        pgtol: f64,
        maxls: i64,
    ) -> Self {
        let n = l.len();
        Self {
            n,
            m,
            l,
            u,
            nbd,
            factr,
            pgtol,
            maxls,
            task: Task::Start,
            task_msg: TaskMsg::NoMsg,
            ln_task: Task::Start,
            ln_task_msg: TaskMsg::NoMsg,
            resume: Resume::LoopTop,
            ws: vec![0.0; m * n],
            wy: vec![0.0; m * n],
            sy: vec![0.0; m * m],
            ss: vec![0.0; m * m],
            wt: vec![0.0; m * m],
            wn: vec![0.0; 4 * m * m],
            snd: vec![0.0; 4 * m * m],
            z: vec![0.0; n],
            r: vec![0.0; n],
            d: vec![0.0; n],
            t: vec![0.0; n],
            xp: vec![0.0; n],
            wa: vec![0.0; 8 * m],
            index: vec![0; n],
            iwhere: vec![0; n],
            indx2: vec![0; n],
            prjctd: false,
            cnstnd: false,
            boxed: false,
            updatd: false,
            nintol: 0,
            iback: 0,
            nskip: 0,
            head: 0,
            col: 0,
            itail: 0,
            iter: 0,
            iupdat: 0,
            nseg: 0,
            nfgv: 0,
            info: 0,
            ifun: 0,
            iword: 0,
            nfree: 0,
            nact: 0,
            ileave: 0,
            nenter: 0,
            theta: 0.0,
            fold: 0.0,
            tol: 0.0,
            dnorm: 0.0,
            gd: 0.0,
            stpmx: 0.0,
            sbgnrm: 0.0,
            stp: 0.0,
            gdold: 0.0,
            dtd: 0.0,
            search: LineSearch::default(),
        }
    }

    /// Resets the limited memory matrices after a failure, as the C code
    /// does before restarting the iteration.
    fn reset_memory(&mut self) {
        self.info = 0;
        self.col = 0;
        self.head = 0;
        self.theta = 1.0;
        self.iupdat = 0;
        self.updatd = false;
    }

    /// `mainlb`: one step of the reverse communication. `f` is the value at
    /// `x` given by the driver; writes to it are local, as the Python
    /// driver passes it by value.
    fn mainlb(&mut self, x: &mut [f64], mut f: f64, g: &mut [f64]) {
        let n = self.n;
        if self.task == Task::Start {
            self.col = 0;
            self.head = 0;
            self.theta = 1.0;
            self.iupdat = 0;
            self.updatd = false;
            self.iback = 0;
            self.itail = 0;
            self.iword = 0;
            self.nact = 0;
            self.ileave = 0;
            self.nenter = 0;
            self.fold = 0.0;
            self.dnorm = 0.0;
            self.gd = 0.0;
            self.sbgnrm = 0.0;
            self.stp = 0.0;
            self.gdold = 0.0;
            self.dtd = 0.0;
            self.iter = 0;
            self.nfgv = 0;
            self.nseg = 0;
            self.nintol = 0;
            self.nskip = 0;
            self.nfree = n as i64;
            self.ifun = 0;
            self.tol = self.factr * EPSMACH;
            self.info = 0;
            self.stpmx = 0.0;
            self.errclb();
            if self.task == Task::Error {
                return;
            }
            self.active(x);
            self.task = Task::Fg;
            self.task_msg = TaskMsg::FgStart;
            return;
        }
        if self.task == Task::Fg && self.task_msg == TaskMsg::FgLnsrch {
            self.resume = Resume::Line666;
        } else if self.task == Task::NewX {
            self.resume = Resume::Line777;
        } else if self.task == Task::Fg && self.task_msg == TaskMsg::FgStart {
            // LINE111.
            self.nfgv = 1;
            self.sbgnrm = projgr(&self.l, &self.u, &self.nbd, x, g);
            if self.sbgnrm <= self.pgtol {
                self.task = Task::Convergence;
                self.task_msg = TaskMsg::ConvGrad;
                return;
            }
            self.resume = Resume::LoopTop;
        } else if self.task == Task::Stop {
            return;
        }

        loop {
            if self.resume == Resume::LoopTop {
                self.iword = -1;
                let wrk;
                if self.cnstnd || self.col == 0 {
                    self.cauchy(x, g);
                    if self.info != 0 {
                        self.reset_memory();
                        continue;
                    }
                    self.nintol += self.nseg;
                    wrk = self.freev();
                    self.nact = n as i64 - self.nfree;
                } else {
                    self.z.copy_from_slice(x);
                    wrk = self.updatd;
                    self.nseg = 0;
                }
                if self.nfree != 0 && self.col != 0 {
                    if wrk {
                        self.formk();
                    }
                    if self.info != 0 {
                        self.reset_memory();
                        continue;
                    }
                    self.cmprlb(x, g);
                    if self.info == 0 {
                        self.subsm(x, g);
                    }
                    if self.info != 0 {
                        self.reset_memory();
                        continue;
                    }
                }
                for i in 0..n {
                    self.d[i] = self.z[i] - x[i];
                }
                self.resume = Resume::Line666;
            }
            if self.resume == Resume::Line666 {
                self.lnsrlb(x, f, g);
                if self.info != 0 || self.iback >= self.maxls {
                    x.copy_from_slice(&self.t);
                    g.copy_from_slice(&self.r);
                    f = self.fold;
                    if self.col == 0 {
                        if self.info == 0 {
                            self.info = -9;
                            self.nfgv -= 1;
                            self.ifun -= 1;
                            self.iback -= 1;
                        }
                        self.task = Task::Abnormal;
                        self.task_msg = TaskMsg::NoMsg;
                        self.iter += 1;
                        return;
                    }
                    if self.info == 0 {
                        self.nfgv -= 1;
                    }
                    self.reset_memory();
                    self.task = Task::Restart;
                    self.task_msg = TaskMsg::NoMsg;
                    self.resume = Resume::LoopTop;
                    continue;
                } else if self.task == Task::Fg && self.task_msg == TaskMsg::FgLnsrch {
                    return;
                }
                self.iter += 1;
                self.sbgnrm = projgr(&self.l, &self.u, &self.nbd, x, g);
                return;
            }
            // LINE777.
            if self.sbgnrm <= self.pgtol {
                self.task = Task::Convergence;
                self.task_msg = TaskMsg::ConvGrad;
                return;
            }
            let ddum = self.fold.abs().max(f.abs()).max(1.0);
            if (self.fold - f) <= self.tol * ddum {
                self.task = Task::Convergence;
                self.task_msg = TaskMsg::ConvF;
                if self.iback >= 10 {
                    self.info = -5;
                }
                return;
            }
            for i in 0..n {
                self.r[i] = g[i] - self.r[i];
            }
            let rr = dnrm2(&self.r).powi(2);
            let dr;
            let ddum;
            if self.stp == 1.0 {
                dr = self.gd - self.gdold;
                ddum = -self.gdold;
            } else {
                dr = (self.gd - self.gdold) * self.stp;
                for value in &mut self.d {
                    *value *= self.stp;
                }
                ddum = -self.gdold * self.stp;
            }
            self.resume = Resume::LoopTop;
            if dr <= EPSMACH * ddum {
                self.nskip += 1;
                self.updatd = false;
                continue;
            }
            self.updatd = true;
            self.iupdat += 1;
            self.matupd(rr, dr);
            self.formt();
            if self.info != 0 {
                self.reset_memory();
                continue;
            }
        }
    }

    fn errclb(&mut self) {
        if self.n == 0 {
            self.task = Task::Error;
            self.task_msg = TaskMsg::ErrorN;
        }
        if self.m == 0 {
            self.task = Task::Error;
            self.task_msg = TaskMsg::ErrorM;
        }
        if self.factr < 0.0 {
            self.task = Task::Error;
            self.task_msg = TaskMsg::ErrorFactr;
        }
        for i in 0..self.n {
            if self.nbd[i] < 0 || self.nbd[i] > 3 {
                self.task = Task::Error;
                self.task_msg = TaskMsg::ErrorNbd;
                self.info = -6;
            }
            if self.nbd[i] == 2 && self.l[i] > self.u[i] {
                self.task = Task::Error;
                self.task_msg = TaskMsg::ErrorNofeas;
                self.info = -7;
            }
        }
    }

    fn active(&mut self, x: &mut [f64]) {
        let (l, u, nbd) = (&self.l, &self.u, &self.nbd);
        self.prjctd = false;
        self.cnstnd = false;
        self.boxed = true;
        for i in 0..self.n {
            if nbd[i] > 0 {
                if nbd[i] <= 2 && x[i] <= l[i] {
                    if x[i] < l[i] {
                        self.prjctd = true;
                        x[i] = l[i];
                    }
                } else if nbd[i] >= 2 && x[i] >= u[i] && x[i] > u[i] {
                    self.prjctd = true;
                    x[i] = u[i];
                }
            }
        }
        for i in 0..self.n {
            if nbd[i] != 2 {
                self.boxed = false;
            }
            if nbd[i] == 0 {
                self.iwhere[i] = -1;
            } else {
                self.cnstnd = true;
                self.iwhere[i] = if nbd[i] == 2 && u[i] - l[i] <= 0.0 {
                    3
                } else {
                    0
                };
            }
        }
    }

    /// `bmv`: product of the middle matrix of the compact L-BFGS formula
    /// with `v`, written to `p`. Both are slices of length `2 * col`.
    fn bmv(&self, v: &[f64], p: &mut [f64]) -> i64 {
        let (m, col) = (self.m, self.col as usize);
        let sy = &self.sy;
        if col == 0 {
            return 0;
        }
        p[col] = v[col];
        for i in 1..col {
            let i2 = col + i;
            let mut ssum = 0.0;
            for k in 0..i {
                ssum += sy[i + m * k] * v[k] / sy[k + m * k];
            }
            p[i2] = v[i2] + ssum;
        }
        let info = dtrtrs_upper(true, col, 1, &self.wt, 0, m, p, col, col);
        if info != 0 {
            return info;
        }
        for i in 0..col {
            p[i] = v[i] / sy[i + m * i].sqrt();
        }
        let info = dtrtrs_upper(false, col, 1, &self.wt, 0, m, p, col, col);
        if info != 0 {
            return info;
        }
        for i in 0..col {
            p[i] = -p[i] / sy[i + m * i].sqrt();
        }
        for i in 0..col {
            let mut ssum = 0.0;
            for k in i + 1..col {
                ssum += sy[k + m * i] * p[col + k] / sy[i + m * i];
            }
            p[i] += ssum;
        }
        0
    }

    /// `cauchy`: the generalized Cauchy point, in `z`. Uses `wa` as `p`
    /// (`wa[0..]`), `c` (`wa[2m..]`), `wbp` (`wa[4m..]`) and `v`
    /// (`wa[6m..]`), and `t` and `indx2` as work arrays.
    fn cauchy(&mut self, x: &[f64], g: &[f64]) {
        let (n, m) = (self.n, self.m);
        let col = self.col as usize;
        let head = self.head as usize;
        let theta = self.theta;
        let (p_off, c_off, wbp_off, v_off) = (0, 2 * m, 4 * m, 6 * m);
        let mut f1 = 0.0;
        let mut tl = 0.0;
        let mut tu = 0.0;
        if self.sbgnrm <= 0.0 {
            self.z.copy_from_slice(x);
            return;
        }
        let mut bnded = true;
        let mut nfree = n as i64;
        let mut nbreak: i64 = -1;
        let mut ibkmin: i64 = 0;
        let mut bkmin = 0.0;
        let col2 = 2 * col;
        for i in 0..col2 {
            self.wa[p_off + i] = 0.0;
        }
        for i in 0..n {
            let neggi = -g[i];
            let nbd = self.nbd[i];
            if self.iwhere[i] != 3 && self.iwhere[i] != -1 {
                if nbd <= 2 {
                    tl = x[i] - self.l[i];
                }
                if nbd >= 2 {
                    tu = self.u[i] - x[i];
                }
                let xlower = nbd <= 2 && tl <= 0.0;
                let xupper = nbd >= 2 && tu <= 0.0;
                self.iwhere[i] = 0;
                if xlower {
                    if neggi <= 0.0 {
                        self.iwhere[i] = 1;
                    }
                } else if xupper {
                    if neggi >= 0.0 {
                        self.iwhere[i] = 2;
                    }
                } else if neggi.abs() <= 0.0 {
                    self.iwhere[i] = -3;
                }
            }
            let mut pointr = head;
            if self.iwhere[i] != 0 && self.iwhere[i] != -1 {
                self.d[i] = 0.0;
            } else {
                self.d[i] = neggi;
                f1 -= neggi * neggi;
                for j in 0..col {
                    self.wa[p_off + j] += self.wy[i + n * pointr] * neggi;
                    self.wa[p_off + col + j] += self.ws[i + n * pointr] * neggi;
                    pointr = (pointr + 1) % m;
                }
                if nbd <= 2 && nbd != 0 && neggi < 0.0 {
                    nbreak += 1;
                    let b = nbreak as usize;
                    self.indx2[b] = i as i64;
                    self.t[b] = tl / (-neggi);
                    if nbreak == 0 || self.t[b] < bkmin {
                        bkmin = self.t[b];
                        ibkmin = nbreak;
                    }
                } else if nbd >= 2 && neggi > 0.0 {
                    nbreak += 1;
                    let b = nbreak as usize;
                    self.indx2[b] = i as i64;
                    self.t[b] = tu / neggi;
                    if nbreak == 0 || self.t[b] < bkmin {
                        bkmin = self.t[b];
                        ibkmin = nbreak;
                    }
                } else {
                    nfree -= 1;
                    self.indx2[nfree as usize] = i as i64;
                    if neggi.abs() > 0.0 {
                        bnded = false;
                    }
                }
            }
        }
        if theta != 1.0 {
            for j in 0..col {
                self.wa[p_off + col + j] *= theta;
            }
        }
        self.z.copy_from_slice(x);
        if nbreak == -1 && nfree == n as i64 {
            return;
        }
        for j in 0..col2 {
            self.wa[c_off + j] = 0.0;
        }
        let mut f2 = -theta * f1;
        let f2_org = f2;
        if col > 0 {
            let p: Vec<f64> = self.wa[p_off..p_off + col2].to_vec();
            let mut v = vec![0.0; col2];
            self.info = self.bmv(&p, &mut v);
            self.wa[v_off..v_off + col2].copy_from_slice(&v);
            if self.info != 0 {
                return;
            }
            f2 -= ddot(col2, &v, &p);
        }
        let mut dtm = -f1 / f2;
        let mut tsum = 0.0;
        self.nseg = 1;
        let mut nleft = nbreak;
        let mut iter: i64 = 0;
        let mut tj = 0.0;
        let daxpy_c = |wa: &mut [f64], alpha: f64| {
            for j in 0..col2 {
                wa[c_off + j] += alpha * wa[p_off + j];
            }
        };
        // As in the C code, the loop ends by `break` or `return`.
        #[allow(clippy::while_immutable_condition)]
        while nbreak > -1 {
            let tj0 = tj;
            let ibp;
            if iter == 0 {
                tj = bkmin;
                ibp = self.indx2[ibkmin as usize] as usize;
            } else {
                if iter == 1 && ibkmin != nbreak {
                    self.t[ibkmin as usize] = self.t[nbreak as usize];
                    self.indx2[ibkmin as usize] = self.indx2[nbreak as usize];
                }
                hpsolb(nleft, &mut self.t, &mut self.indx2, iter - 1);
                tj = self.t[nleft as usize];
                ibp = self.indx2[nleft as usize] as usize;
            }
            let dt = tj - tj0;
            if dtm < dt {
                if dtm <= 0.0 {
                    dtm = 0.0;
                }
                tsum += dtm;
                for i in 0..n {
                    self.z[i] += tsum * self.d[i];
                }
                if col > 0 {
                    daxpy_c(&mut self.wa, dtm);
                }
                return;
            }
            tsum += dt;
            nleft -= 1;
            iter += 1;
            let mut dibp = self.d[ibp];
            self.d[ibp] = 0.0;
            let zibp;
            if dibp > 0.0 {
                zibp = self.u[ibp] - x[ibp];
                self.z[ibp] = self.u[ibp];
                self.iwhere[ibp] = 2;
            } else {
                zibp = self.l[ibp] - x[ibp];
                self.z[ibp] = self.l[ibp];
                self.iwhere[ibp] = 1;
            }
            // `nbreak` is the index of the last breakpoint, so this test of
            // the C code never holds; it is kept as it is.
            if nleft == -1 && nbreak == n as i64 {
                dtm = dt;
                if col > 0 {
                    daxpy_c(&mut self.wa, dtm);
                }
                return;
            }
            self.nseg += 1;
            let dibp2 = dibp * dibp;
            f1 = f1 + dt * f2 + dibp2 - theta * dibp * zibp;
            f2 -= theta * dibp2;
            if col > 0 {
                daxpy_c(&mut self.wa, dt);
                let mut pointr = head;
                for j in 0..col {
                    self.wa[wbp_off + j] = self.wy[ibp + n * pointr];
                    self.wa[wbp_off + col + j] = theta * self.ws[ibp + n * pointr];
                    pointr = (pointr + 1) % m;
                }
                let wbp: Vec<f64> = self.wa[wbp_off..wbp_off + col2].to_vec();
                let mut v = vec![0.0; col2];
                self.info = self.bmv(&wbp, &mut v);
                self.wa[v_off..v_off + col2].copy_from_slice(&v);
                if self.info != 0 {
                    return;
                }
                let wmc = ddot(col2, &self.wa[c_off..], &v);
                let wmp = ddot(col2, &self.wa[p_off..], &v);
                let wmw = ddot(col2, &wbp, &v);
                dibp = -dibp;
                for j in 0..col2 {
                    self.wa[p_off + j] += dibp * wbp[j];
                }
                dibp = -dibp;
                f1 += dibp * wmc;
                f2 = f2 + dibp * 2.0 * wmp - dibp2 * wmw;
            }
            f2 = (EPSMACH * f2_org).max(f2);
            if nleft >= 0 {
                dtm = -f1 / f2;
            } else if bnded {
                dtm = 0.0;
                break;
            } else {
                dtm = -f1 / f2;
                break;
            }
        }
        if dtm <= 0.0 {
            dtm = 0.0;
        }
        tsum += dtm;
        for i in 0..n {
            self.z[i] += tsum * self.d[i];
        }
        if col > 0 {
            daxpy_c(&mut self.wa, dtm);
        }
    }

    /// `freev`: entering and leaving variables, and the free set in `index`.
    /// Returns `wrk`.
    fn freev(&mut self) -> bool {
        let n = self.n as i64;
        self.nenter = 0;
        self.ileave = n;
        if self.iter > 0 && self.cnstnd {
            for i in 0..self.nfree {
                let k = self.index[i as usize];
                if self.iwhere[k as usize] > 0 {
                    self.ileave -= 1;
                    self.indx2[self.ileave as usize] = k;
                }
            }
            for i in self.nfree..n {
                let k = self.index[i as usize];
                if self.iwhere[k as usize] <= 0 {
                    self.indx2[self.nenter as usize] = k;
                    self.nenter += 1;
                }
            }
        }
        let wrk = self.ileave < n || self.nenter > 0 || self.updatd;
        self.nfree = 0;
        let mut iact = n;
        for i in 0..n {
            if self.iwhere[i as usize] <= 0 {
                self.index[self.nfree as usize] = i;
                self.nfree += 1;
            } else {
                iact -= 1;
                self.index[iact as usize] = i;
            }
        }
        wrk
    }

    /// `formk`: the LEL^T factorization of the indefinite matrix K, in `wn`,
    /// with `snd` as `wn1`.
    fn formk(&mut self) {
        let (n, m) = (self.n, self.m);
        let col = self.col as usize;
        let head = self.head as usize;
        let nsub = self.nfree as usize;
        let (nenter, ileave) = (self.nenter as usize, self.ileave as usize);
        let theta = self.theta;
        let m2 = 2 * m;
        let (ws, wy, sy) = (&self.ws, &self.wy, &self.sy);
        let (ind, indx2) = (&self.index, &self.indx2);
        let wn1 = &mut self.snd;
        let upcl;
        if self.updatd {
            if self.iupdat > m as i64 {
                for jy in 0..m - 1 {
                    let js = m + jy;
                    let count = m - (jy + 1);
                    for k in 0..count {
                        wn1[jy + m2 * jy + k] = wn1[(jy + 1) + m2 * (jy + 1) + k];
                    }
                    for k in 0..count {
                        wn1[js + m2 * js + k] = wn1[(js + 1) + m2 * (js + 1) + k];
                    }
                    for k in 0..m - 1 {
                        wn1[m + m2 * jy + k] = wn1[(m + 1) + m2 * (jy + 1) + k];
                    }
                }
            }
            let (pbegin, pend, dbegin, dend) = (0, nsub, nsub, n);
            let iy = col - 1;
            let is = m + col - 1;
            let mut ipntr = head + col - 1;
            if ipntr >= m {
                ipntr -= m;
            }
            let mut jpntr = head;
            for jy in 0..col {
                let js = m + jy;
                let (mut temp1, mut temp2, mut temp3) = (0.0, 0.0, 0.0);
                for &k1 in &ind[pbegin..pend] {
                    let k1 = k1 as usize;
                    temp1 += wy[k1 + n * ipntr] * wy[k1 + n * jpntr];
                }
                for &k1 in &ind[dbegin..dend] {
                    let k1 = k1 as usize;
                    temp2 += ws[k1 + n * ipntr] * ws[k1 + n * jpntr];
                    temp3 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
                }
                wn1[iy + m2 * jy] = temp1;
                wn1[is + m2 * js] = temp2;
                wn1[is + m2 * jy] = temp3;
                jpntr = (jpntr + 1) % m;
            }
            let jy = col - 1;
            let mut jpntr = head + col - 1;
            if jpntr >= m {
                jpntr -= m;
            }
            let mut ipntr = head;
            for i in 0..col {
                let is = m + i;
                let mut temp3 = 0.0;
                for &k1 in &ind[pbegin..pend] {
                    let k1 = k1 as usize;
                    temp3 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
                }
                ipntr = (ipntr + 1) % m;
                wn1[is + m2 * jy] = temp3;
            }
            upcl = col - 1;
        } else {
            upcl = col;
        }
        let mut ipntr = head;
        for iy in 0..upcl {
            let is = m + iy;
            let mut jpntr = head;
            for jy in 0..=iy {
                let js = m + jy;
                let (mut temp1, mut temp2, mut temp3, mut temp4) = (0.0, 0.0, 0.0, 0.0);
                for &k1 in &indx2[..nenter] {
                    let k1 = k1 as usize;
                    temp1 += wy[k1 + n * ipntr] * wy[k1 + n * jpntr];
                    temp2 += ws[k1 + n * ipntr] * ws[k1 + n * jpntr];
                }
                for &k1 in &indx2[ileave..n] {
                    let k1 = k1 as usize;
                    temp3 += wy[k1 + n * ipntr] * wy[k1 + n * jpntr];
                    temp4 += ws[k1 + n * ipntr] * ws[k1 + n * jpntr];
                }
                wn1[iy + m2 * jy] = wn1[iy + m2 * jy] + temp1 - temp3;
                wn1[is + m2 * js] = wn1[is + m2 * js] - temp2 + temp4;
                jpntr = (jpntr + 1) % m;
            }
            ipntr = (ipntr + 1) % m;
        }
        let mut ipntr = head;
        for is in m..m + upcl {
            let mut jpntr = head;
            for jy in 0..upcl {
                let (mut temp1, mut temp3) = (0.0, 0.0);
                for &k1 in &indx2[..nenter] {
                    let k1 = k1 as usize;
                    temp1 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
                }
                for &k1 in &indx2[ileave..n] {
                    let k1 = k1 as usize;
                    temp3 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
                }
                if is <= jy + m {
                    wn1[is + m2 * jy] = wn1[is + m2 * jy] + temp1 - temp3;
                } else {
                    wn1[is + m2 * jy] = wn1[is + m2 * jy] - temp1 + temp3;
                }
                jpntr = (jpntr + 1) % m;
            }
            ipntr = (ipntr + 1) % m;
        }
        let wn = &mut self.wn;
        for iy in 0..col {
            let is = col + iy;
            let is1 = m + iy;
            for jy in 0..=iy {
                let js = col + jy;
                let js1 = m + jy;
                wn[jy + m2 * iy] = wn1[iy + m2 * jy] / theta;
                wn[js + m2 * is] = wn1[is1 + m2 * js1] * theta;
            }
            for jy in 0..iy {
                wn[jy + m2 * is] = -wn1[is1 + m2 * jy];
            }
            for jy in iy..col {
                wn[jy + m2 * is] = wn1[is1 + m2 * jy];
            }
            wn[iy + m2 * iy] += sy[iy + m * iy];
        }
        if dpotrf_upper(wn, 0, col, m2) != 0 {
            self.info = -1;
            return;
        }
        let col2 = 2 * col;
        let (factor, rest) = wn.split_at_mut(m2 * col);
        dtrtrs_upper(true, col, col, factor, 0, m2, rest, 0, m2);
        for is in col..col2 {
            for js in is..col2 {
                let dot = ddot(col, &wn[m2 * is..], &wn[m2 * js..]);
                wn[is + m2 * js] += dot;
            }
        }
        if dpotrf_upper(wn, col + m2 * col, col, m2) != 0 {
            self.info = -2;
        }
    }

    /// `formt`: the upper half of `T = theta*SS + L*D^(-1)*L'`, factored.
    fn formt(&mut self) {
        let m = self.m;
        let col = self.col as usize;
        let theta = self.theta;
        let (wt, sy, ss) = (&mut self.wt, &self.sy, &self.ss);
        for j in 0..col {
            wt[m * j] = theta * ss[m * j];
        }
        for i in 1..col {
            for j in i..col {
                let k1 = i.min(j);
                let mut ddum = 0.0;
                for k in 0..k1 {
                    ddum += (sy[i + m * k] * sy[j + m * k]) / sy[k + m * k];
                }
                wt[i + m * j] = ddum + theta * ss[i + m * j];
            }
        }
        if dpotrf_upper(wt, 0, col, m) != 0 {
            self.info = -3;
        }
    }

    /// `cmprlb`: the reduced gradient `r = -Z'B(xcp - xk) - Z'g`, using `c`
    /// from `cauchy` in `wa[2m..]`.
    fn cmprlb(&mut self, x: &[f64], g: &[f64]) {
        let (n, m) = (self.n, self.m);
        let col = self.col as usize;
        if !self.cnstnd && col > 0 {
            for i in 0..n {
                self.r[i] = -g[i];
            }
            return;
        }
        for i in 0..self.nfree as usize {
            let k = self.index[i] as usize;
            self.r[i] = -self.theta * (self.z[k] - x[k]) - g[k];
        }
        let c: Vec<f64> = self.wa[2 * m..2 * m + 2 * col].to_vec();
        let mut v = vec![0.0; 2 * col];
        self.info = self.bmv(&c, &mut v);
        self.wa[..2 * col].copy_from_slice(&v);
        if self.info != 0 {
            self.info = -8;
            return;
        }
        let mut pointr = self.head as usize;
        for j in 0..col {
            let a1 = self.wa[j];
            let a2 = self.theta * self.wa[col + j];
            for i in 0..self.nfree as usize {
                let k = self.index[i] as usize;
                self.r[i] = self.r[i] + self.wy[k + n * pointr] * a1 + self.ws[k + n * pointr] * a2;
            }
            pointr = (pointr + 1) % m;
        }
    }

    /// `subsm`: the subspace minimization, moving `z` (`x` in the C code)
    /// with the reduced gradient `r` (`d`). `xx` and `gg` are the iterate and
    /// its gradient.
    fn subsm(&mut self, xx: &[f64], gg: &[f64]) {
        let (n, m) = (self.n, self.m);
        let nsub = self.nfree as usize;
        let col = self.col as usize;
        let theta = self.theta;
        if nsub == 0 {
            return;
        }
        let mut pointr = self.head as usize;
        for i in 0..col {
            let (mut temp1, mut temp2) = (0.0, 0.0);
            for j in 0..nsub {
                let k = self.index[j] as usize;
                temp1 += self.wy[k + n * pointr] * self.r[j];
                temp2 += self.ws[k + n * pointr] * self.r[j];
            }
            self.wa[i] = temp1;
            self.wa[col + i] = theta * temp2;
            pointr = (pointr + 1) % m;
        }
        let m2 = 2 * m;
        let col2 = 2 * col;
        self.info = dtrtrs_upper(true, col2, 1, &self.wn, 0, m2, &mut self.wa, 0, m2);
        if self.info != 0 {
            return;
        }
        for i in 0..col {
            self.wa[i] = -self.wa[i];
        }
        self.info = dtrtrs_upper(false, col2, 1, &self.wn, 0, m2, &mut self.wa, 0, m2);
        if self.info != 0 {
            return;
        }
        let mut pointr = self.head as usize;
        for jy in 0..col {
            let js = col + jy;
            for i in 0..nsub {
                let k = self.index[i] as usize;
                self.r[i] = self.r[i]
                    + (self.wy[k + n * pointr] * self.wa[jy] / theta)
                    + (self.ws[k + n * pointr] * self.wa[js]);
            }
            pointr = (pointr + 1) % m;
        }
        let temp = 1.0 / theta;
        for value in &mut self.r[..nsub] {
            *value *= temp;
        }
        self.iword = 0;
        self.xp.copy_from_slice(&self.z);
        let (l, u, nbd) = (&self.l, &self.u, &self.nbd);
        let (x, d) = (&mut self.z, &mut self.r);
        for i in 0..nsub {
            let k = self.index[i] as usize;
            let dk = d[i];
            let xk = x[k];
            if nbd[k] != 0 {
                if nbd[k] == 1 {
                    x[k] = l[k].max(xk + dk);
                    if x[k] == l[k] {
                        self.iword = 1;
                    }
                } else if nbd[k] == 2 {
                    let xk = l[k].max(xk + dk);
                    x[k] = u[k].min(xk);
                    if x[k] == l[k] || x[k] == u[k] {
                        self.iword = 1;
                    }
                } else if nbd[k] == 3 {
                    x[k] = u[k].min(xk + dk);
                    if x[k] == u[k] {
                        self.iword = 1;
                    }
                }
            } else {
                x[k] = xk + dk;
            }
        }
        if self.iword == 0 {
            return;
        }
        let mut dd_p = 0.0;
        for i in 0..n {
            dd_p += (x[i] - xx[i]) * gg[i];
        }
        if dd_p > 0.0 {
            x.copy_from_slice(&self.xp);
        } else {
            return;
        }
        let mut alpha = 1.0;
        let mut temp1 = 1.0;
        let mut ibd = 0;
        for i in 0..nsub {
            let k = self.index[i] as usize;
            let dk = d[i];
            if nbd[k] != 0 {
                if dk < 0.0 && nbd[k] <= 2 {
                    let temp2 = l[k] - x[k];
                    if temp2 >= 0.0 {
                        temp1 = 0.0;
                    } else if dk * alpha < temp2 {
                        temp1 = temp2 / dk;
                    }
                } else if dk > 0.0 && nbd[k] >= 2 {
                    let temp2 = u[k] - x[k];
                    if temp2 <= 0.0 {
                        temp1 = 0.0;
                    } else if dk * alpha > temp2 {
                        temp1 = temp2 / dk;
                    }
                }
                if temp1 < alpha {
                    alpha = temp1;
                    ibd = i;
                }
            }
        }
        if alpha < 1.0 {
            let dk = d[ibd];
            let k = self.index[ibd] as usize;
            if dk > 0.0 {
                x[k] = u[k];
                d[ibd] = 0.0;
            } else if dk < 0.0 {
                x[k] = l[k];
                d[ibd] = 0.0;
            }
        }
        for i in 0..nsub {
            let k = self.index[i] as usize;
            x[k] += alpha * d[i];
        }
    }

    /// `lnsrlb`: the line search along `d`, with `dcsrch`.
    fn lnsrlb(&mut self, x: &mut [f64], f: f64, g: &[f64]) {
        let n = self.n;
        let (ftol, gtol, xtol) = (1e-3, 0.9, 0.1);
        if self.task_msg != TaskMsg::FgLnsrch {
            self.dnorm = dnrm2(&self.d);
            self.dtd = self.dnorm.powi(2);
            self.stpmx = 1.0e10;
            if self.cnstnd {
                if self.iter == 0 {
                    self.stpmx = 1.0;
                } else {
                    for i in 0..n {
                        let a1 = self.d[i];
                        let nbd = self.nbd[i];
                        if nbd != 0 {
                            if a1 < 0.0 && nbd <= 2 {
                                let a2 = self.l[i] - x[i];
                                if a2 >= 0.0 {
                                    self.stpmx = 0.0;
                                } else if a1 * self.stpmx < a2 {
                                    self.stpmx = a2 / a1;
                                }
                            } else if a1 > 0.0 && nbd >= 2 {
                                let a2 = self.u[i] - x[i];
                                if a2 <= 0.0 {
                                    self.stpmx = 0.0;
                                } else if a1 * self.stpmx > a2 {
                                    self.stpmx = a2 / a1;
                                }
                            }
                        }
                    }
                }
            }
            self.stp = if self.iter == 0 && !self.boxed {
                (1.0 / self.dnorm).min(self.stpmx)
            } else {
                1.0
            };
            self.t.copy_from_slice(x);
            self.r.copy_from_slice(g);
            self.fold = f;
            self.ifun = 0;
            self.iback = 0;
            self.ln_task = Task::Start;
            self.ln_task_msg = TaskMsg::NoMsg;
        }
        self.gd = ddot(n, g, &self.d);
        if self.ifun == 0 {
            self.gdold = self.gd;
            if self.gd >= 0.0 {
                self.info = -4;
                return;
            }
        }
        self.dcsrch(f, self.gd, ftol, gtol, xtol, 0.0, self.stpmx);
        if self.ln_task != Task::Convergence && self.ln_task != Task::Warning {
            self.task = Task::Fg;
            self.task_msg = TaskMsg::FgLnsrch;
            self.ifun += 1;
            self.nfgv += 1;
            self.iback = self.ifun - 1;
            if self.stp == 1.0 {
                x.copy_from_slice(&self.z);
            } else {
                for i in 0..n {
                    x[i] = self.stp * self.d[i] + self.t[i];
                    let nbd = self.nbd[i];
                    if nbd == 1 || nbd == 2 {
                        x[i] = x[i].max(self.l[i]);
                    }
                    if nbd == 2 || nbd == 3 {
                        x[i] = x[i].min(self.u[i]);
                    }
                }
            }
        } else {
            self.task = Task::NewX;
            self.task_msg = TaskMsg::NoMsg;
        }
    }

    /// `matupd`: updates the limited memory matrices with the new pair.
    fn matupd(&mut self, rr: f64, dr: f64) {
        let (n, m) = (self.n, self.m);
        if self.iupdat <= m as i64 {
            self.col = self.iupdat;
            self.itail = (self.head + self.iupdat - 1) % m as i64;
        } else {
            self.itail = (self.itail + 1) % m as i64;
            self.head = (self.head + 1) % m as i64;
        }
        let itail = self.itail as usize;
        self.ws[itail * n..(itail + 1) * n].copy_from_slice(&self.d);
        self.wy[itail * n..(itail + 1) * n].copy_from_slice(&self.r);
        self.theta = rr / dr;
        let col = self.col as usize;
        if self.iupdat > m as i64 {
            for j in 1..col {
                for k in 0..j {
                    self.ss[m * (j - 1) + k] = self.ss[1 + m * j + k];
                }
                for k in 0..col - j {
                    self.sy[(j - 1) + m * (j - 1) + k] = self.sy[j + m * j + k];
                }
            }
        }
        let mut pointr = self.head as usize;
        for j in 0..col - 1 {
            self.sy[col - 1 + m * j] = ddot(n, &self.d, &self.wy[pointr * n..]);
            self.ss[j + m * (col - 1)] = ddot(n, &self.ws[pointr * n..], &self.d);
            pointr = (pointr + 1) % m;
        }
        self.ss[(col - 1) + m * (col - 1)] = if self.stp == 1.0 {
            self.dtd
        } else {
            self.stp * self.stp * self.dtd
        };
        self.sy[(col - 1) + m * (col - 1)] = dr;
    }

    /// `dcsrch`: the Moré-Thuente line search, on `self.stp`.
    #[allow(clippy::too_many_arguments)]
    fn dcsrch(
        &mut self,
        f: f64,
        g: f64,
        ftol: f64,
        gtol: f64,
        xtol: f64,
        stpmin: f64,
        stpmax: f64,
    ) {
        let (xtrapl, xtrapu) = (1.1, 4.0);
        let s = &mut self.search;
        if self.ln_task == Task::Start {
            let stp = self.stp;
            if stp < stpmin {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorStp1;
            }
            if stp > stpmax {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorStp2;
            }
            if g >= 0.0 {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorInitg;
            }
            if ftol < 0.0 {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorFtol;
            }
            if gtol < 0.0 {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorGtol;
            }
            if xtol < 0.0 {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorXtol;
            }
            if stpmin < 0.0 {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorStpmin;
            }
            if stpmax < stpmin {
                self.ln_task = Task::Error;
                self.ln_task_msg = TaskMsg::ErrorStpmax;
            }
            if self.ln_task == Task::Error {
                return;
            }
            s.brackt = false;
            s.stage = 1;
            s.finit = f;
            s.ginit = g;
            s.gtest = ftol * s.ginit;
            s.width = stpmax - stpmin;
            s.width1 = s.width / 0.5;
            s.stx = 0.0;
            s.fx = s.finit;
            s.gx = s.ginit;
            s.sty = 0.0;
            s.fy = s.finit;
            s.gy = s.ginit;
            s.stmin = 0.0;
            s.stmax = stp + xtrapu * stp;
            self.ln_task = Task::Fg;
            self.ln_task_msg = TaskMsg::NoMsg;
            return;
        }
        let stp = &mut self.stp;
        let ftest = s.finit + *stp * s.gtest;
        if s.stage == 1 && f <= ftest && g >= 0.0 {
            s.stage = 2;
        }
        if s.brackt && (*stp <= s.stmin || *stp >= s.stmax) {
            self.ln_task = Task::Warning;
            self.ln_task_msg = TaskMsg::WarnRound;
        }
        if s.brackt && (s.stmax - s.stmin) <= xtol * s.stmax {
            self.ln_task = Task::Warning;
            self.ln_task_msg = TaskMsg::WarnXtol;
        }
        if *stp == stpmax && f <= ftest && g <= s.gtest {
            self.ln_task = Task::Warning;
            self.ln_task_msg = TaskMsg::WarnStpmax;
        }
        if *stp == stpmin && (f > ftest || g >= s.gtest) {
            self.ln_task = Task::Warning;
            self.ln_task_msg = TaskMsg::WarnStpmin;
        }
        if f <= ftest && g.abs() <= gtol * (-s.ginit) {
            self.ln_task = Task::Convergence;
        }
        if self.ln_task == Task::Warning || self.ln_task == Task::Convergence {
            return;
        }
        if s.stage == 1 && f <= s.fx && f > ftest {
            let fm = f - *stp * s.gtest;
            let mut fxm = s.fx - s.stx * s.gtest;
            let mut fym = s.fy - s.sty * s.gtest;
            let gm = g - s.gtest;
            let mut gxm = s.gx - s.gtest;
            let mut gym = s.gy - s.gtest;
            dcstep(
                &mut s.stx,
                &mut fxm,
                &mut gxm,
                &mut s.sty,
                &mut fym,
                &mut gym,
                stp,
                fm,
                gm,
                &mut s.brackt,
                s.stmin,
                s.stmax,
            );
            s.fx = fxm + s.stx * s.gtest;
            s.fy = fym + s.sty * s.gtest;
            s.gx = gxm + s.gtest;
            s.gy = gym + s.gtest;
        } else {
            dcstep(
                &mut s.stx,
                &mut s.fx,
                &mut s.gx,
                &mut s.sty,
                &mut s.fy,
                &mut s.gy,
                stp,
                f,
                g,
                &mut s.brackt,
                s.stmin,
                s.stmax,
            );
        }
        if s.brackt {
            if (s.sty - s.stx).abs() >= 0.66 * s.width1 {
                *stp = s.stx + 0.5 * (s.sty - s.stx);
            }
            s.width1 = s.width;
            s.width = (s.sty - s.stx).abs();
        }
        if s.brackt {
            s.stmin = s.stx.min(s.sty);
            s.stmax = s.stx.max(s.sty);
        } else {
            s.stmin = *stp + xtrapl * (*stp - s.stx);
            s.stmax = *stp + xtrapu * (*stp - s.stx);
        }
        *stp = stp.max(stpmin);
        *stp = stp.min(stpmax);
        if (s.brackt && (*stp <= s.stmin || *stp >= s.stmax))
            || (s.brackt && s.stmax - s.stmin <= xtol * s.stmax)
        {
            *stp = s.stx;
        }
        self.ln_task = Task::Fg;
        self.ln_task_msg = TaskMsg::NoMsg;
    }
}

/// `projgr`: the infinity norm of the projected gradient. A NaN gradient
/// gives NaN.
fn projgr(l: &[f64], u: &[f64], nbd: &[i64], x: &[f64], g: &[f64]) -> f64 {
    let mut sbgnrm: f64 = 0.0;
    for i in 0..x.len() {
        let mut gi = g[i];
        if gi.is_nan() {
            return gi;
        }
        if nbd[i] != 0 {
            if gi < 0.0 {
                if nbd[i] >= 2 {
                    gi = (x[i] - u[i]).max(gi);
                }
            } else if nbd[i] <= 2 {
                gi = (x[i] - l[i]).min(gi);
            }
        }
        sbgnrm = sbgnrm.max(gi.abs());
    }
    sbgnrm
}

/// `hpsolb`: heap sort step on the breakpoints `t[0..=n]`.
fn hpsolb(n: i64, t: &mut [f64], iorder: &mut [i64], iheap: i64) {
    if iheap == 0 {
        for k in 2..=n + 1 {
            let ddum = t[(k - 1) as usize];
            let indxin = iorder[(k - 1) as usize];
            let mut i = k;
            while i > 1 {
                let j = i / 2;
                if ddum < t[(j - 1) as usize] {
                    t[(i - 1) as usize] = t[(j - 1) as usize];
                    iorder[(i - 1) as usize] = iorder[(j - 1) as usize];
                    i = j;
                } else {
                    break;
                }
            }
            t[(i - 1) as usize] = ddum;
            iorder[(i - 1) as usize] = indxin;
        }
    }
    if n > 0 {
        let mut i: i64 = 1;
        let out = t[0];
        let indxout = iorder[0];
        let ddum = t[n as usize];
        let indxin = iorder[n as usize];
        loop {
            let mut j = i + i;
            if j <= n {
                if t[j as usize] < t[(j - 1) as usize] {
                    j += 1;
                }
                if t[(j - 1) as usize] < ddum {
                    t[(i - 1) as usize] = t[(j - 1) as usize];
                    iorder[(i - 1) as usize] = iorder[(j - 1) as usize];
                    i = j;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        t[(i - 1) as usize] = ddum;
        iorder[(i - 1) as usize] = indxin;
        t[n as usize] = out;
        iorder[n as usize] = indxout;
    }
}

/// `dcstep`: a safeguarded step for the line search.
#[allow(clippy::too_many_arguments)]
fn dcstep(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: &mut f64,
    fp: f64,
    dp: f64,
    brackt: &mut bool,
    stpmin: f64,
    stpmax: f64,
) {
    let sgnd = dp * (*dx / dx.abs());
    let stpf;
    if fp > *fx {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs().max(dp.abs()));
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0) * (*stp - *stx);
        stpf = if (stpc - *stx).abs() < (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        *brackt = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs().max(dp.abs()));
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpc
        } else {
            stpq
        };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs().max(dp.abs()));
        let mut gamma = s * (0.0_f64.max((theta / s).powi(2) - (*dx / s) * (dp / s))).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            *stp + r * (*stx - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        if *brackt {
            let mut candidate = if (stpc - *stp).abs() < (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            candidate = if *stp > *stx {
                (*stp + 0.66 * (*sty - *stp)).min(candidate)
            } else {
                (*stp + 0.66 * (*sty - *stp)).max(candidate)
            };
            stpf = candidate;
        } else {
            let candidate = if (stpc - *stp).abs() > (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = stpmax.min(candidate).max(stpmin);
        }
    } else if *brackt {
        let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
        let s = theta.abs().max(dy.abs().max(dp.abs()));
        let mut gamma = s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
        if *stp > *sty {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dy;
        let r = p / q;
        stpf = *stp + r * (*sty - *stp);
    } else if *stp > *stx {
        stpf = stpmax;
    } else {
        stpf = stpmin;
    }
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    *stp = stpf;
}

/// Options of [`minimize_lbfgsb`], with the defaults of
/// `scipy.optimize.minimize(method="L-BFGS-B")`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsbOptions {
    /// Number of corrections kept in the limited memory matrix, `maxcor`.
    pub maxcor: usize,
    /// Relative reduction of the function that stops the iteration, `ftol`.
    pub ftol: f64,
    /// Projected gradient norm that stops the iteration, `gtol`.
    pub gtol: f64,
    /// Maximum number of function evaluations, `maxfun`.
    pub maxfun: usize,
    /// Maximum number of iterations, `maxiter`.
    pub maxiter: usize,
    /// Maximum number of line search steps per iteration, `maxls`.
    pub maxls: usize,
}

impl Default for LbfgsbOptions {
    fn default() -> Self {
        Self {
            maxcor: 10,
            ftol: 2.220_446_049_250_313e-9,
            gtol: 1e-5,
            maxfun: 15000,
            maxiter: 15000,
            maxls: 20,
        }
    }
}

/// Result of [`minimize_lbfgsb`], as the `OptimizeResult` of SciPy.
#[derive(Debug, Clone, PartialEq)]
pub struct LbfgsbResult {
    /// Solution.
    pub x: Vec<f64>,
    /// Value of the function at the last evaluation, `fun`.
    pub fun: f64,
    /// Gradient at `x`, `jac`.
    pub jac: Vec<f64>,
    /// Number of function evaluations, `nfev`.
    pub nfev: usize,
    /// Number of gradient evaluations, `njev`.
    pub njev: usize,
    /// Number of iterations, `nit`.
    pub nit: usize,
    /// 0 on convergence, 1 when a limit is reached, 2 otherwise.
    pub status: i64,
    /// Message of the C code, such as
    /// `"CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL"`.
    pub message: String,
    /// Whether the iteration converged.
    pub success: bool,
}

/// Minimizes `fun` from `x0` with L-BFGS-B, as
/// `scipy.optimize.minimize(fun, x0, method="L-BFGS-B", jac=True,
/// bounds=bounds, options=...)`.
///
/// `fun` returns the value and the gradient at a point. `bounds` holds one
/// `(lower, upper)` pair per variable, or a single pair for all of them,
/// with infinities for unbounded sides.
/// As SciPy, consecutive evaluations at the same point are counted once
/// and computed once.
///
/// The iterates are `f64`. As in SciPy, the type of `x0` sets where `fun`
/// is evaluated: without bounds, the points are rounded to `T` before each
/// evaluation, so a `f32` start evaluates `fun` at `f32` points. With
/// bounds, `numpy.clip` promotes the start to `f64` and the points are not
/// rounded.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for an upper bound below its lower
/// bound, a number of bounds other than one or the length of `x0`, or
/// `maxls` of zero, and
/// [`Error::Unsupported`] when every variable is fixed by its bounds, where
/// SciPy takes another path. Errors of `fun` are returned as they are.
pub fn minimize_lbfgsb<T, Fun>(
    mut fun: Fun,
    x0: &[T],
    bounds: Option<&[(f64, f64)]>,
    options: &LbfgsbOptions,
) -> Result<LbfgsbResult>
where
    T: Float,
    Fun: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let n = x0.len();
    let mut x: Vec<f64> = x0.iter().map(|v| v.as_f64()).collect();
    // ScalarFunction evaluates at points cast to the type of its start.
    let round = bounds.is_none();
    let evaluation_point = |x: &[f64]| -> Vec<f64> {
        if round {
            x.iter().map(|&v| T::from_f64(v).as_f64()).collect()
        } else {
            x.to_vec()
        }
    };
    let mut l = vec![0.0; n];
    let mut u = vec![0.0; n];
    let mut nbd = vec![0_i64; n];
    if let Some(bounds) = bounds {
        if bounds.iter().any(|(lower, upper)| upper < lower) {
            return Err(Error::invalid_input(
                "An upper bound is less than the corresponding lower bound.",
            ));
        }
        // A single pair is broadcast to every variable, as NumPy does.
        let bounds: Vec<(f64, f64)> = match bounds.len() {
            len if len == n => bounds.to_vec(),
            1 => vec![bounds[0]; n],
            _ => {
                return Err(Error::invalid_input(
                    "The number of bounds is not compatible with the length of `x0`.",
                ));
            }
        };
        if n > 0 && bounds.iter().all(|(lower, upper)| lower == upper) {
            return Err(Error::unsupported(
                "minimize_lbfgsb with every variable fixed by its bounds",
            ));
        }
        for (i, &(lower, upper)) in bounds.iter().enumerate() {
            // np.clip(x0, lower, upper).
            x[i] = x[i].max(lower).min(upper);
            if !lower.is_infinite() {
                l[i] = lower;
            }
            if !upper.is_infinite() {
                u[i] = upper;
            }
            nbd[i] = match (!lower.is_infinite(), !upper.is_infinite()) {
                (false, false) => 0,
                (true, false) => 1,
                (true, true) => 2,
                (false, true) => 3,
            };
        }
    }
    let factr = options.ftol / f64::EPSILON;

    // ScalarFunction evaluates the function at x0 when it is created.
    let mut last_x = evaluation_point(&x);
    let (mut f, mut g) = fun(&last_x)?;
    let mut nfev = 1;
    if options.maxls == 0 {
        return Err(Error::invalid_input("maxls must be positive."));
    }
    let mut state = Lbfgsb::new(
        options.maxcor,
        l,
        u,
        nbd,
        factr,
        options.gtol,
        options.maxls as i64,
    );
    let mut n_iterations = 0;
    let mut g_work = vec![0.0; n];
    loop {
        g_work.copy_from_slice(&g);
        state.mainlb(&mut x, f, &mut g_work);
        g.copy_from_slice(&g_work);
        match state.task {
            Task::Fg => {
                // numpy.array_equal of the iterate and the last point.
                if x != last_x {
                    last_x = evaluation_point(&x);
                    (f, g) = fun(&last_x)?;
                    nfev += 1;
                }
            }
            Task::NewX => {
                n_iterations += 1;
                if n_iterations >= options.maxiter {
                    state.task = Task::Stop;
                    state.task_msg = TaskMsg::StopItercount;
                } else if nfev > options.maxfun {
                    state.task = Task::Stop;
                    state.task_msg = TaskMsg::StopIter;
                }
            }
            _ => break,
        }
    }
    let status = if state.task == Task::Convergence {
        0
    } else if nfev > options.maxfun || n_iterations >= options.maxiter {
        1
    } else {
        2
    };
    Ok(LbfgsbResult {
        x,
        fun: f,
        jac: g,
        nfev,
        njev: nfev,
        nit: n_iterations,
        status,
        message: format!("{}: {}", state.task.as_str(), state.task_msg.as_str()),
        success: status == 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &[f64]) -> Result<(f64, Vec<f64>)> {
        let (a, b) = (x[0], x[1]);
        let f = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
        let g = vec![
            -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
            200.0 * (b - a * a),
        ];
        Ok((f, g))
    }

    #[test]
    fn minimizes_the_rosenbrock_function() {
        let result =
            minimize_lbfgsb(rosenbrock, &[-1.2, 1.0], None, &LbfgsbOptions::default()).unwrap();
        assert!(result.success, "{}", result.message);
        assert!((result.x[0] - 1.0).abs() < 1e-4 && (result.x[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn respects_bounds() {
        let bounds = [(2.0, 3.0), (f64::NEG_INFINITY, 0.5)];
        let result = minimize_lbfgsb(
            rosenbrock,
            &[2.5, 0.0],
            Some(&bounds),
            &LbfgsbOptions::default(),
        )
        .unwrap();
        assert_eq!(result.x[0], 2.0);
        assert_eq!(result.x[1], 0.5);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let options = LbfgsbOptions::default();
        assert!(
            minimize_lbfgsb(
                rosenbrock,
                &[0.0, 0.0, 0.0],
                Some(&[(0.0, 1.0), (0.0, 1.0)]),
                &options
            )
            .is_err()
        );
        let bounds = [(1.0, 0.0), (0.0, 1.0)];
        assert!(minimize_lbfgsb(rosenbrock, &[0.0, 0.0], Some(&bounds), &options).is_err());
        let options = LbfgsbOptions {
            maxls: 0,
            ..LbfgsbOptions::default()
        };
        assert!(minimize_lbfgsb(rosenbrock, &[0.0, 0.0], None, &options).is_err());
    }
}
