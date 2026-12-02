// VCP Library
// http ://verified.computation.jp
//   
// VCP Library is licensed under the BSD 3 - clause "New" or "Revised" License
// Copyright(c) 2017, Kouta Sekine <k.sekine@computation.jp>
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met :
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and / or other materials provided with the distribution.
// * Neither the name of the Kouta Sekine nor the names of its contributors
//   may be used to endorse or promote products derived from this software
//   without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED.IN NO EVENT SHALL KOUTA SEKINE BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// ---------------------------------------------------------------------------
// test_advection_FEM.cpp
//
// Verified counterpart of test_spnewton_advection_2dFEM.cpp, and the
// NON-SELF-ADJOINT counterpart of test_Emden_2dFEM.cpp.
//
//   - Delta u = b . grad u + u^2   in Omega,   u = 0 on d Omega
//   b = R [ -y + 1/2 , x - 1/2 ]^T ,   R = 27/4 = 6.75   (div b = 0)
//
// Omega is chosen at run time (see "RUN-TIME ARGUMENTS" below):
//   square : (0,1)^2                      (the default)
//   lshape : (0,1)^2 \ [1/2,1]^2
//   cube   : (0,1)^3                      (see "THE CUBE AND THE GENERAL g" below)
//   decaprism : (regular decagon of radius 1/2 about (1/2,1/2) rounded to 1/16) x (0,1),
//               treated as cube
// The same equation and the same b are used on square and lshape.
//
// The square and the advection field follow the first example of section 5 of
//   Y. Watanabe, T. Kinoshita, M. T. Nakao, Appl. Numer. Math. 154 (2020) 36-46.
// SIGN: that paper's operator is -Delta + b_WKN . grad + c_WKN, so
// b_WKN = -b and c_WKN = -2 u^ (see the manuscript, remark "C_h route").
//
// WHAT IS DIFFERENT FROM test_Emden_2dFEM.cpp
// -------------------------------------------
// f'[u^] v = b . grad v + 2 u^ v is NOT L^2-self-adjoint and is NOT bounded on
// L^2.  The formal adjoint on V_N (assumption (A3) of the manuscript) is
//
//   f'[u^]^* psi = - b . grad psi - (div b) psi + 2 u^ psi          (A3)
//
// (integration by parts; the boundary term vanishes because the first argument
// is in H^1_0, and the interior-edge terms cancel because b . n is single
// valued -- here b is a continuous piecewise polynomial).  Consequently TWO
// families of right hand sides appear, with different roles:
//
//   eta_i      := f'[u^]^* psi_i        domain side   ->  X, Y, Lambda, J
//   eta~_i     := f'[u^]   psi_i        range  side   ->  X~, Y~, Lambda~, J~
//
// and the exact norm of the second term becomes
//
//   || Theta || = || X~^{1/2} G^{-1} X^{1/2} ||_2 ,   G = D - Q (NOT symmetric),
//
// bounded by || Y~^{1/2} G^{-1} Y^{1/2} ||_2 (two-variable Loewner monotonicity).
// Because G is not symmetric this 2-norm is not an eigenvalue of a pencil.  The
// manuscript reduces it to the symmetric pencil
//
//   G Y~^{-1} G^T v = lambda Y v ,     || Theta || <= 1 / sqrt(min_i lambda_i) ,
//
// but that form is NUMERICALLY UNUSABLE here: it needs a LOWER bound of the
// SMALLEST eigenvalue of a pencil whose spectrum is the SQUARE of the original
// one, and the verified eigensolver returns enclosures whose absolute width is
// governed by the largest eigenvalue.  MEASURED (P^2, h = 1/2, b = 0, ni = 49):
// the spectrum runs to 1.1e9 and the smallest eigenvalue comes back as
// [-61.0, 1920.5] around a true value of about 930 -- no bound at all, even
// though the enclosure of G Y~^{-1} G^T itself has relative width 1.3e-7.
// With the present b (R = 27/4) the same form happens to give a bound at
// P^2, h = 1/2 (0.0304182, against 0.0282169 from (*) below), but none again at
// P^3, h = 1/2; it is therefore kept only as a printed reference.
//
// This file therefore uses the EQUIVALENT lambda_MAX form
//
//   || Y~^{1/2} G^{-1} Y^{1/2} ||_2^2 = lambda_max( Y A Y , Y ) ,
//   A := G^{-T} Y~ G^{-1}                                              (*)
//
// (substitute x = Y u in lambda_max(A, Y^{-1})), for which an UPPER bound of
// the LARGEST eigenvalue is what is needed -- the direction the verified
// eigensolver is accurate in, and no inverse of Y or Y~ is formed.  MEASURED at
// the same setting (b = 0): [1.07554e-3, 1.07561e-3], i.e. a relative width of 7e-5,
// giving 0.0327965 (the self-adjoint route of test_Emden_2dFEM.cpp gives
// 0.032814 for a slightly different u^).  In the self-adjoint case (*) reduces
// to lambda = 1/mu^2 for G v = mu Y v, i.e. to 1/min|mu| as it must.
//
// The bijectivity of T is still certified: the two verified solves with G^T in
// (*) fail (vcp::verification_error) unless G is regular, which by lemma "T"
// is exactly the bijectivity of T.  The old pencil is still evaluated and
// printed as a reference so that the two can be compared.
//
// Everything else (rational mesh, exact equilibration in RT_q, the Prager-Synge
// matrix inclusion, the Galerkin lower bound) is as in test_Emden_2dFEM.cpp,
// with every object duplicated into a tilde version.  The flux solves double
// from ni to 2*ni; the saddle matrix is the same for both families, so only the
// right hand sides differ.
//
// EXACTNESS POLICY (both stages)
// ------------------------------
//   * the domain and the mesh are built in EXACT RATIONAL arithmetic and only
//     then converted -- to double for the Newton solve, to intervals for the
//     verified stage (convert_mesh: enclose once).
//   * b is given by its EXACT rational coefficients and is restricted to each
//     element by poly_field::restrict_to, so its Bernstein coefficients are
//     interval ENCLOSURES of the exact ones; b never passes through a double.
//   * every constant that is claimed as a bound is an ITYPE.  A quantity that
//     is only an upper bound is stored as the POINT interval [u, u] with u its
//     rounded-up value, a lower bound as [l, l] rounded down, and every further
//     combination of bounds is done in interval arithmetic.  Ratios printed for
//     the reader are marked "(display)" and are not claims.
//
// Build (headers only; kv and the vcp tree are needed):
//     g++ -O2 -std=c++11 -I<path to vcp root> -I<path to kv> test_advection_2dFEM.cpp
// add -fopenmp to use the parallel assembly paths of fe_space.
//
// RUN-TIME ARGUMENTS
// ------------------
//   [<domain> <k> <h_num> <h_den> <initial_value>
//             [<memory_budget_gib> <time_budget_hours>
//              [<sigma_num> <sigma_den> <layers>]]]
//   domain        : square | lshape     (cube has a form of its own, below)
//   k             : FEM degree (P^k)
//   h_num / h_den : mesh size as an exact rational
//   initial_value : the constant every unknown of the Newton iteration starts from
//   sigma_num / sigma_den, layers : grading of the mesh toward the re-entrant
//                   corner (1/2,1/2) of lshape (see "CORNER GRADING" below);
//                   0 < sigma_num < sigma_den, layers >= 0, domain = lshape
//   cube <k> <h_num> <h_den> <initial_value> <memory_budget_gib>
//        <time_budget_hours> <R_num> <R_den> <a_num> <a_den>
//   decaprism : the same form as cube
//   R_num / R_den : R of the advection field (positive integers)
//   a_num / a_den : a of the nonlinear term (a_num >= 0, a_den > 0, integers)
// No argument is the same as "square 2 1 2 40 8 3".  Anything else that does
// not fit these forms prints the usage and exits with code 2.
// A run interrupted by an exception (a line "aborted: ...") exits with code 1.
// The environment variable ADV_PRECISION (an integer from 1 to 17) replaces the
// default output precision 6; measure_tables.sh sets it to 17.
// The environment variable ADV_GRAPHICS_DIV (an integer from 1 to 32) is the
// number of subdivisions per element of the graphics output (the lattice of
// output_uh_for_graphics); when it is not set the output is what it was
// (the vertices only).  It changes the graphics files only, no computed value.
//
// The environment variable ADV_C0H_CACHE (a file path; cube only) keeps the
// constants C_{0,h} of the element shapes between runs (see below).
//
// DIAGNOSTICS OF Y: when the environment variable ADV_DIAG_Y is exactly "1",
// lines starting with "[diag] " are written in verify_I_minus_S_bounds, after
// Y and Y~ are built and before the eigsymge of the second term: the size, max |mid|,
// max rad and an upper bound of || rad ||_inf of Y and Y~; the eigenvalues of
// mid(Y), mid(Y~) in floating point ("(float)": not a claim); max |mid| of the
// two terms of Y; max rad of Hh, Kh, Hht, Kht; and a REFERENCE value, the
// eigsymge bound with Y^ := mid(Y) + t I (t = the upper bound of
// || rad(Y) ||_inf) in place of Y and the same A.  None of these is used for a
// claim, and the claimed computation is not changed.  Any other value of the
// variable, or none, does nothing.
//
// Y-HAT IN PLACE OF Y (always; no environment variable): in every computation
// that puts Y on the right hand side of a generalized eigenvalue problem --
// the second term, eigsymge(Y A Y, Y), and tau_TB, norm_lmax(G, Sr, Y) -- the
// matrix Y^ := mid(Y) + t I is used in place of Y, t an upper bound of
// || rad(Y) ||_inf (make_y_hat below; built once and used for both).
// Every symmetric Y' in the enclosure [Y] satisfies Y' <= Y^ in the Loewner
// order: E := Y' - mid([Y]) is symmetric with |E_ij| <= rad([Y])_ij, hence
// || E ||_2 <= || E ||_inf <= t.  The exact Y >= 0 is in [Y], so Y <= Y^.
// For A >= 0, lam_max(A^{1/2} Y A^{1/2}) is monotone in Y, so
//   lam_max(Y A Y, Y) = lam_max(A^{1/2} Y A^{1/2})
//                    <= lam_max(A^{1/2} Y^ A^{1/2}) = lam_max(Y^ A Y^, Y^)
// (second term: A = G^{-T} Y~ G^{-1}; tau_TB: A = G^{-T} Sr G^{-1}).  eigsymge
// certifies Y^ regular, and Y^ >= Y >= 0, so Y^ is positive definite.  The log
// has the lines
//   [value]   Y-hat shift t        : <t>      (second term)
//   [value]   tau_TB Y-hat shift t : <t>      (tau_TB)
// and the line "lam_max(YAY,Y) sup" keeps its name and carries the value with
// Y^.  If eigsymge with Y^ throws, the exception goes out (verification
// failed).
//
// X-HAT IN PLACE OF X~ ON THE LEFT (always; no environment variable): in every
// claimed computation that puts the interval matrix X~ (Yt in the code) on the
// LEFT -- the second term, adjoint_conjugate(G, X~), and tau_CT,
// norm_lmax(G, X~, Sr) -- the point matrix X^ := mid(X~) + t I is used in
// place of X~, t an upper bound of || rad(X~) ||_inf (the same make_y_hat;
// built once and used for both).  Every symmetric X' in the enclosure [X~]
// satisfies X' <= X^ in the Loewner order (as for Y^), and
// W^T X' W <= W^T X^ W for every W, so
//   lam_max(S^{1/2} G^{-T} X' G^{-1} S^{1/2})
//     <= lam_max(S^{1/2} G^{-T} X^ G^{-1} S^{1/2})
// (tau_CT: S = Sr; second term: S = Y^).  X^ only stands on the left, so no
// regularity of X^ is needed (X^ >= X' >= 0).  The point matrix avoids the
// growth of the interval width of X~ through the interval products and
// eigsymge.  The log has the lines
//   [value]   X-hat shift t        : <t>      (second term)
//   [value]   tau_CT X-hat shift t : <t>      (tau_CT)
// The reference values (lambda_min_form, second_term_lower, diag_y) keep Yt.
//
// THE CUBE AND THE GENERAL g
// --------------------------
// The nonlinear term is a polynomial of degree <= 3 with exact rational
// coefficients, g(u) = c0 + c1 u + c2 u^2 + c3 u^3 (model_problem below):
//   square, lshape : g(u) = u^2, through the ORIGINAL code path (f_u = s^2,
//                    df_u = 2 s, q = max(p_b + k - 1, 2k), K_L = l 2 C_s4^2 C_s2,
//                    2 K_L eta = l 2 C_s4^2 C_s2 2 eta);
//                    every operation, and therefore every printed digit, is
//                    what it was before the cube was added.
//   cube           : - Delta u = b . grad u + 1 + u + u^2 - a u^3,
//                    b = R [ -y + 1/2 , x - 1/2 , 0 ]^T (a rotation about the
//                    z axis, div b = 0), R and a from the command line.
//   decaprism      : the same equation and the same treatment as the cube; only
//                    the cross section differs (the decagon of experiment_domain:
//                    the regular decagon of radius 1/2 about (1/2,1/2) with its
//                    vertices rounded to denominator 16, area 47/64).
// What differs on the cube:
//   * the mesh is generate_mesh of extruded_domain (meshgen3.hpp): the unit
//     square extruded over z in [0,1];
//   * the mesh of the constants lambda_1, C_{s,2}, C_{s,4} has h_e = 1/4;
//   * the degree of the equilibrated fluxes is q = max(p_b + k - 1, (deg g) k);
//   * C_h: there is no unsquared ritz_projection_error_constant_h01 in three
//     dimensions, so C_h^2 = ritz_projection_error_constant_h01_sq(Th, k, c0h_sq)
//     and C_h is an upper bound of the square root of its upper end.  c0h_sq =
//     max_K C_{k-1}(K)^2 is found shape by shape: the similarity class of an
//     element is the exact key of the dictionary (constants::detail::dict_key_of);
//     a class the dictionary serves is taken from it, any other is computed by
//     ondemand_l2_projection_constant_sq<3,T> (minutes per class).  With
//     ADV_C0H_CACHE the computed values are kept in that file, one line
//       3 <d> [<key>] <upper bound of C_d(K)^2 / h(K)^2 as a decimal string>
//     per (class, d); the string is the one the library rounds UP in exact
//     arithmetic, it is read back through constant_from_string (outward), and
//     the value read is checked to be >= the computed upper end;
//   * K_L and 2 K_L eta: with ||v||_H10 <= 2 eta,
//       || g'[u^+v] - g'[u^] ||_B(H10,H^-1)
//         <= ( 2|c2| C_s4^2 C_s2 + 6|c3| ||u^||_L4 C_s4^3 + 6|c3| C_s4^4 eta ) 2 eta
//     and 2 K_L eta = ||L^-1|| times the right hand side (Hoelder 4,4,4,4), i.e.
//     the Lipschitz constant K_L is ||L^-1|| times the bracket;
//     ||u^||_L4^4 = int u^^4 is enclosed in interval arithmetic.  For c3 = 0
//     and c2 = 1 the original formula is used unchanged;
//   * the TIME gate keeps its formula (fitted to two dimensional runs): on the
//     cube it is an extrapolation and the budget is whatever the caller gives.
// Lines written only on the cube: "g", "hypercircle degree q", the C_0h lines,
// "||u^||_L4" and the three "K term" lines.
//
// NON-COERCIVITY OF THE LINEARIZATION (three lines after "max | uh |")
// --------------------------------------------------------------------
// When the Newton iteration has converged, the program encloses in interval
// arithmetic, for F'[u^] = -Delta - b . grad - g'[u^] (g'[u^] = 2 u^ on
// square and lshape),
//   (F'u^,u^) upper     : an upper bound of q = ( F'[u^] u^, u^ )
//                         = || grad u^ ||^2 - ( b . grad u^, u^ ) - ( g'[u^] u^, u^ )
//                         (square, lshape: the last term is 2 int u^3)
//   |u^|_H10^2 lower    : a lower bound of || u^ ||_H10^2 = || grad u^ ||_L2^2
//   (F'u^,u^)/|u^|^2 up : an upper bound of q / || u^ ||_H10^2 (the first
//                         divided by the second), or "not negative" when the
//                         upper bound of q is not negative
// A negative upper bound of q shows that F'[u^] is not coercive.  Nothing is
// printed when the Newton iteration has not converged.  No other value changes.
//
// CORNER GRADING (only when the three grading arguments are given)
// ----------------------------------------------------------------
// Without the grading arguments the program is exactly what it was: the mesh
// is vcp::bfem::generate_mesh and the Newton iteration starts from the constant.
// With them,
//   * the mesh is vcp::bfem::generate_mesh_adaptive (meshgen_adapt.hpp): the
//     coarse triangulation is bisected toward the re-entrant corner
//     (refine_geometric_corner: ratio sigma, the given number of layers,
//     gradient beta = 1 - sigma) and then refined uniformly down to h as before.
//     The mesh of the constants (h_e = 1/64) is NOT graded.
//   * the Newton iteration still starts from the constant.  ONLY IF that does
//     not converge, the same problem is solved on the uniform mesh (same
//     domain, k, h; constant start) and its solution is moved to the graded
//     mesh as the new start: the Bernstein coefficient of the index alpha on
//     the element with vertices v_0, v_1, v_2 is set to the value of the
//     uniform solution at the control point x_alpha = sum_i alpha_i v_i / k
//     (control-point approximation; a start only, in double, no accuracy is
//     claimed).  The verified stage only ever sees the solution that converged
//     on the graded mesh.
//   * ONLY IF the uniform mesh of the same h does not converge either, the
//     problem is solved on the uniform mesh of 2h (h doubled ONCE; 2 h_num /
//     h_den in lowest terms; constant start), and its solution is moved
//     directly to the graded mesh in the same way.  Then "newton start" reads
//     "interpolated from the uniform mesh h = <2h> (constant <c> diverged on
//     the refined and the uniform h = <h> meshes; uniform Newton converged in
//     <i> iterations)".  If that diverges as well, "interpolation impossible".
// Lines written only in this case: "corner grading", "edge length (min)",
// "edge length (max)", "newton start", and the stages newton_uniform,
// newton_uniform_coarse (only when the uniform mesh of h diverged) and
// newton_transfer.
//
// PROGRESS LINES
// --------------
// So that a run of several days can be followed, and so that the values of the
// stages that DID finish survive when a later stage does not, the program writes
//   [stage] <name> begin|end elapsed=<seconds since start> rss_kb=<max RSS>
//   [stage] eigsymge <name> elapsed=... rss_kb=...      (before each eigsymge)
//   [value] <the same label and value as in the summary printed at the end>
// to the standard output and flushes after each line.  These lines only report;
// they do not change any computed value.
//
// SADDLE SOLVE RECORD
// -------------------
// After the verified saddle solve lss(A, B, X) -- whether it succeeds or
// throws -- four [value] lines are written from last_verify_info of A:
// "saddle ||RA-I||_inf sup" (lss_g_norm_sup), "saddle residual sup"
// (lss_t_norm_sup), "saddle rows done" (lss_rows_done) and "saddle verify
// stage" (stage).  When it throws, the same exception is rethrown after them.
// When the environment variable ADV_STOP_AFTER_SADDLE is exactly "1", a
// successful saddle solve is followed by the line
// "[stage] stopped after saddle_lss (ADV_STOP_AFTER_SADDLE)" and the program
// ends there with exit code 0 (no later stage is computed).  Any other value,
// or none, changes nothing.
// When ADV_DUMP_SADDLE names a directory, the saddle matrix [A] is written
// there before the solve (saddle_record::dump; the format is given there).
// Unset or empty, nothing is written.
//
// SADDLE SCALING
// --------------
// The saddle system [A] X = [B] is solved as (D [A] D) Y = D [B], X = D Y,
// with the point diagonal D = diag(2^e_i) of saddle_scaling (e_i from mid(P_ii)
// and from mid(N) and mid(P_ii); see there).  For every A in [A], B in [B],
// (D A D) Y = D B and A (D Y) = B are the same equations, so the enclosures
// computed in interval arithmetic are enclosures of X whatever D is.  The
// line "saddle scaling exponent min/max" gives min e_i and max e_i.  The
// saddle record lines and ADV_DUMP_SADDLE refer to D [A] D.  The file
// test_advection_2dFEM.cpp is the same program without this scaling.
// ---------------------------------------------------------------------------

#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <array>
#include <memory>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <map>
#include <utility>
#include <chrono>
#include <cstdlib>
#include <cerrno>
#include <climits>

#include <sys/resource.h>      // getrusage: maximum resident set size

// --- interval scalars for the verified stage.  kv's rounding backend must be
// --- included before any vcp header that instantiates an interval policy.
// --- vcp/spimats.hpp が正本(SPI-P2 で統合; VCP-C1 C1-4)。
#include <kv/interval.hpp>
#include <kv/rdouble.hpp>

#include <vcp/tlapack/tlapack_double.hpp>

#include <vcp/mats.hpp>
#include <vcp/pdblas.hpp>
#include <vcp/pidblas.hpp>
#include <vcp/imats.hpp>

#include <vcp/spmats.hpp>
#include <vcp/spimats.hpp>
#include <vcp/spumar.hpp>
#include <vcp/spcmodumar.hpp>

#include <vcp/matrix.hpp>
#include <vcp/matrix_assist.hpp>

#include <vcp/spmatrix.hpp>
#include <vcp/vcp_converter.hpp>

#include <vcp/spnewton.hpp>

#include <vcp/bfem/meshgen.hpp>
#include <vcp/bfem/meshgen3.hpp>
#include <vcp/bfem/meshgen_adapt.hpp>
#include <vcp/bfem/fe_space.hpp>
#include <vcp/bfem/dirichlet.hpp>
#include <vcp/bfem/poly1.hpp>
#include <vcp/bfem/poly_field.hpp>
#include <vcp/bfem/element_op.hpp>
#include <vcp/bfem/graphics.hpp>

#include <vcp/bfem/meshgen_convert.hpp>
#include <vcp/bfem/rt/rt_space.hpp>
#include <vcp/bfem/rt/broken_space.hpp>
#include <vcp/bfem/rt/rt_assemble.hpp>
#include <vcp/bfem/constants/poisson_constants.hpp>

#include <vcp/vcp_timer.hpp>

// ===========================================================================
// Progress lines (see "PROGRESS LINES" at the top of this file).
// ===========================================================================
namespace progress {

inline std::chrono::steady_clock::time_point& origin() {
    static std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    return t0;
}
inline double elapsed() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - origin()).count();
}
// maximum resident set size so far, in kB (Linux ru_maxrss); -1 if unavailable
inline long max_rss_kb() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return static_cast<long>(ru.ru_maxrss);
}
inline void line(const std::string& what) {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(3);
    o << "[stage] " << what << " elapsed=" << elapsed() << " rss_kb=" << max_rss_kb();
    std::cout << o.str() << std::endl;                  // endl flushes
}
inline void begin(const std::string& name) { line(name + " begin"); }
inline void end(const std::string& name)   { line(name + " end"); }
inline void eig(const std::string& name)   { line("eigsymge " + name); }

// progress::value() << "label : " << x;   writes "[value] label : x" (17 digits)
// and flushes when the temporary dies.
struct value {
    std::ostringstream o;
    value() { o.precision(17); }
    template <class X> value& operator<<(const X& x) { o << x; return *this; }
    ~value() { std::cout << "[value] " << o.str() << std::endl; }
};

} // namespace progress

// ===========================================================================
// Record of the verified saddle solve (see "SADDLE SOLVE RECORD" at the top).
// ===========================================================================
namespace saddle_record {

// thrown after saddle_lss when ADV_STOP_AFTER_SADDLE is "1"; NOT a
// std::exception, so no catch (const std::exception&) on the way takes it
struct stop_after_saddle {};

inline bool stop_requested() {
    const char* e = std::getenv("ADV_STOP_AFTER_SADDLE");
    return e != nullptr && std::string(e) == "1";
}

// spmatrix<T, P> derives from its policy P protectedly; last_verify_info is a
// public (mutable) member of the policy spimats.  The C-style cast converts to
// the inaccessible but unambiguous base (allowed, [expr.cast]); vcp/ is not
// changed.  The values are a record of the computation, not a claim.
template <class SPM>
inline void report(const SPM& A) {
    const typename SPM::policy_type& pol = (const typename SPM::policy_type&)A;
    progress::value() << "  saddle ||RA-I||_inf sup : " << pol.last_verify_info.lss_g_norm_sup;
    progress::value() << "  saddle residual sup     : " << pol.last_verify_info.lss_t_norm_sup;
    progress::value() << "  saddle rows done        : " << pol.last_verify_info.lss_rows_done;
    progress::value() << "  saddle verify stage     : " << pol.last_verify_info.stage;
}

// When ADV_DUMP_SADDLE names a directory, write the interval saddle matrix
// [A] there as <dir>/saddle_n<rows>_nnz<nnz>.bin (little endian):
//   int64 rows, cols, nnz; int64 row_ptr[rows+1]; int64 col[nnz];
//   float64 lower[nnz]; float64 upper[nnz]          (CSR of [A])
// for program/development/probes/saddle_cond.py.  Unset or empty: nothing.
template <class SPM>
inline void dump(const SPM& A) {
    const char* d = std::getenv("ADV_DUMP_SADDLE");
    if (d == nullptr || *d == '\0') return;
    const SPM C = A.as_csr();
    const auto& outer = C.outer_index();
    const auto& inner = C.inner_index();
    const auto& val = C.values();
    const long long rows = static_cast<long long>(C.rowsize());
    const long long cols = static_cast<long long>(C.columnsize());
    const long long nnz = static_cast<long long>(val.size());
    if (static_cast<long long>(outer.size()) != rows + 1 ||
        static_cast<long long>(inner.size()) != nnz)
        throw std::runtime_error("ADV_DUMP_SADDLE: unexpected CSR sizes");
    std::ostringstream fn;
    fn << d << "/saddle_n" << rows << "_nnz" << nnz << ".bin";
    std::ofstream f(fn.str().c_str(), std::ios::binary);
    if (!f) throw std::runtime_error("ADV_DUMP_SADDLE: cannot open " + fn.str());
    auto put_i = [&f](long long x) { f.write(reinterpret_cast<const char*>(&x), sizeof x); };
    auto put_d = [&f](double x) { f.write(reinterpret_cast<const char*>(&x), sizeof x); };
    put_i(rows); put_i(cols); put_i(nnz);
    for (std::size_t i = 0; i < outer.size(); ++i) put_i(static_cast<long long>(outer[i]));
    for (std::size_t i = 0; i < inner.size(); ++i) put_i(static_cast<long long>(inner[i]));
    for (std::size_t i = 0; i < val.size(); ++i) put_d(val[i].lower());
    for (std::size_t i = 0; i < val.size(); ++i) put_d(val[i].upper());
    f.close();
    if (!f) throw std::runtime_error("ADV_DUMP_SADDLE: write failed " + fn.str());
    progress::line("saddle matrix written to " + fn.str());
}

} // namespace saddle_record

// ===========================================================================
// The domain, given ONCE by its exact rational vertices (counterclockwise).
// The SAME polygon is meshed for the finite element space (mesh size h) and
// for the eigenvalue bound behind C_{s,2} and C_{s,4} (mesh size 1/64).
// ===========================================================================
namespace experiment_domain {

typedef vcp::bfem::rational rat;

inline std::array< rat, 2 > vertex(int xn, int xd, int yn, int yd) {
    std::array< rat, 2 > v;
    v[0] = rat(xn, xd);
    v[1] = rat(yn, yd);
    return v;
}

inline bool is_known(const std::string& name) {
    return name == "square" || name == "lshape" || name == "cube" || name == "decaprism";
}

// space dimension of the domain
inline int dimension(const std::string& name) {
    return (name == "cube" || name == "decaprism") ? 3 : 2;
}

// tag for choosing the two or the three dimensional version of a function
template <int D> struct dim {};

inline const char* description(const std::string& name) {
    if (name == "cube") return "cube    (0,1)^3";
    if (name == "decaprism")
        return "decaprism (regular decagon of radius 1/2 about (1/2,1/2) rounded to 1/16) x (0,1)";
    return name == "lshape" ? "lshape  (0,1)^2 \\ [1/2,1]^2" : "square  (0,1)^2";
}

inline vcp::bfem::polygon_domain< rat > make(const std::string& name) {
    vcp::bfem::polygon_domain< rat > Omega;
    if (name == "square") {
        Omega.outer.push_back(vertex(0, 1, 0, 1));
        Omega.outer.push_back(vertex(1, 1, 0, 1));
        Omega.outer.push_back(vertex(1, 1, 1, 1));
        Omega.outer.push_back(vertex(0, 1, 1, 1));
    } else if (name == "lshape") {
        Omega.outer.push_back(vertex(0, 1, 0, 1));
        Omega.outer.push_back(vertex(1, 1, 0, 1));
        Omega.outer.push_back(vertex(1, 1, 1, 2));
        Omega.outer.push_back(vertex(1, 2, 1, 2));
        Omega.outer.push_back(vertex(1, 2, 1, 1));
        Omega.outer.push_back(vertex(0, 1, 1, 1));
    } else if (name == "decagon") {
        // the cross section of decaprism (not a domain of its own on the command
        // line): the regular decagon of radius 1/2 about (1/2,1/2) with its
        // vertices rounded to denominator 16, counterclockwise; it is convex and
        // its area is 47/64.  The coordinates are dyadic, so they (and the
        // midpoints of every refinement) are exact in binary floating point: the
        // exact rational computation of C_{0,h} requires point-interval vertices.
        Omega.outer.push_back(vertex(1, 1, 1, 2));
        Omega.outer.push_back(vertex(7, 8, 13, 16));
        Omega.outer.push_back(vertex(5, 8, 1, 1));
        Omega.outer.push_back(vertex(3, 8, 1, 1));
        Omega.outer.push_back(vertex(1, 8, 13, 16));
        Omega.outer.push_back(vertex(0, 1, 1, 2));
        Omega.outer.push_back(vertex(1, 8, 3, 16));
        Omega.outer.push_back(vertex(3, 8, 0, 1));
        Omega.outer.push_back(vertex(5, 8, 0, 1));
        Omega.outer.push_back(vertex(7, 8, 3, 16));
    } else {
        throw std::invalid_argument("unknown domain: " + name);
    }
    return Omega;
}

// The cube (0,1)^3: the unit square extruded over z in [0,1] (meshgen3.hpp).
// The decaprism: the decagon extruded over z in [0,1].
inline vcp::bfem::extruded_domain< rat > make_extruded(const std::string& name) {
    if (name != "cube" && name != "decaprism")
        throw std::invalid_argument("not a three dimensional domain: " + name);
    vcp::bfem::extruded_domain< rat > dom;
    dom.base = make(name == "cube" ? "square" : "decagon");
    dom.z0 = rat(0);
    dom.z1 = rat(1);
    return dom;
}

// The uniform mesh of the domain with the edge-length bound h (exact rational).
inline vcp::bfem::mesh< 2, rat > uniform_mesh(dim<2>, const std::string& name, const rat& h) {
    vcp::bfem::meshgen_status< 2 > status;
    return vcp::bfem::generate_mesh(make(name), h, status);
}
inline vcp::bfem::mesh< 3, rat > uniform_mesh(dim<3>, const std::string& name, const rat& h) {
    vcp::bfem::meshgen_status< 3 > status;
    return vcp::bfem::generate_mesh(make_extruded(name), h, status);
}

// an array of D copies of z (fe_function has no default constructor)
template <class F> std::array< F, 2 > array_of(dim<2>, const F& z) {
    std::array< F, 2 > a = { z, z };
    return a;
}
template <class F> std::array< F, 3 > array_of(dim<3>, const F& z) {
    std::array< F, 3 > a = { z, z, z };
    return a;
}

// Grading toward the re-entrant corner of lshape (run-time arguments 8-10).
struct corner_grading {
    bool enabled;
    int  sigma_num, sigma_den;      // sigma = sigma_num / sigma_den in (0,1)
    int  layers;                    // >= 0
    corner_grading() : enabled(false), sigma_num(1), sigma_den(2), layers(0) {}
};

// The number (in the order of input, from 0) of THE vertex of the domain whose
// coordinates are exactly (1/2,1/2), found by comparing rationals -- the number
// is not written down by hand.  Throws unless there is exactly one.
inline int reentrant_corner_vertex(const vcp::bfem::polygon_domain< rat >& Omega) {
    const rat half(1, 2);
    int id = -1, count = 0;
    for (std::size_t i = 0; i < Omega.outer.size(); ++i) {
        if (Omega.outer[i][0] == half && Omega.outer[i][1] == half) {
            id = static_cast<int>(i);
            ++count;
        }
    }
    if (count != 1) {
        std::ostringstream m;
        m << "corner grading: " << count
          << " vertices of the domain are exactly (1/2,1/2); exactly one is needed";
        throw std::runtime_error(m.str());
    }
    return id;
}

} // namespace experiment_domain

// ===========================================================================
// The advection field, given ONCE by its exact rational coefficients.
// ---------------------------------------------------------------------------
// b = (R_num/R_den) [ -y + 1/2 , x - 1/2 ]^T.  Both components are polynomials
// of degree ADVECTION_B_DEGREE = 1 in the coordinates, so they lie in V_h^1 for
// every triangulation, and div b = 0.  The SAME numbers are used by the Newton
// stage (as _T) and by the verified stage (as an interval); nothing is written
// as a decimal literal.
// In three dimensions b = (R_num/R_den) [ -y + 1/2 , x - 1/2 , 0 ]^T (the same
// rotation, about the z axis; div b = 0), with R from the command line.
// ===========================================================================
namespace advection_field {

const int  R_num = 27;      // R = 27/4 = 6.75, the value of section 5 of WKN2020
const int  R_den = 4;
const int  B_DEGREE = 1;    // deg b  (p in the manuscript's q = max(k+p-1, mk))

// b_d as a poly_field over the scalar type S.  R is formed as the exact
// quotient of two integers in S: for an interval S this is the tightest
// enclosure of R, and for a dyadic R it is exact.
template <class S>
void make_b(std::array< vcp::bfem::poly_field<2, S>, 2 >& b,
            const int r_num = R_num, const int r_den = R_den) {
    const S R = S(r_num) / S(r_den);
    const S half = S(1) / S(2);
    b[0] = vcp::bfem::poly_field<2, S>();
    b[1] = vcp::bfem::poly_field<2, S>();
    b[0].add_term(-R,        0, 1);        // -R y
    b[0].add_term( R * half, 0, 0);        // +R/2
    b[1].add_term( R,        1, 0);        //  R x
    b[1].add_term(-R * half, 0, 0);        // -R/2
}
template <class S>
void make_b(std::array< vcp::bfem::poly_field<3, S>, 3 >& b,
            const int r_num, const int r_den) {
    const S R = S(r_num) / S(r_den);
    const S half = S(1) / S(2);
    b[0] = vcp::bfem::poly_field<3, S>();
    b[1] = vcp::bfem::poly_field<3, S>();
    b[2] = vcp::bfem::poly_field<3, S>();   // 0
    b[0].add_term(-R,        0, 1, 0);     // -R y
    b[0].add_term( R * half, 0, 0, 0);     // +R/2
    b[1].add_term( R,        1, 0, 0);     //  R x
    b[1].add_term(-R * half, 0, 0, 0);     // -R/2
}

} // namespace advection_field

// ===========================================================================
// The problem: R of the advection field and the nonlinear term
//   g(s) = c_0 + c_1 s + c_2 s^2 + c_3 s^3 ,   c_k = num[k] / den[k]  (exact).
// "original" marks g(s) = s^2 of square and lshape: there every stage runs the
// code it ran before g became general (s^2 and 2 s written out), so that no
// digit of those runs changes.  Otherwise g, g' and s -> g'(s) s are built as
// poly1 from the rational coefficients: the quotient is formed in S, which is
// an enclosure for an interval S and the nearest double for the Newton stage
// (where any rounding is harmless).
// ===========================================================================
namespace model_problem {

struct nonlinearity {
    int  num[4], den[4];
    bool original;
    nonlinearity() : original(true) {
        for (int k = 0; k < 4; ++k) { num[k] = 0; den[k] = 1; }
        num[2] = 1;                                   // g(s) = s^2
    }
    int degree() const {
        for (int k = 3; k >= 1; --k) if (num[k] != 0) return k;
        return 0;
    }
    template <class S> S coeff(const int k) const { return S(num[k]) / S(den[k]); }
    // g
    template <class S> vcp::bfem::poly1< S > g() const {
        std::vector< S > a(static_cast<std::size_t>(degree() + 1), S(0));
        for (int k = 0; k <= degree(); ++k) a[k] = coeff<S>(k);
        return vcp::bfem::poly1< S >::from_coeffs(a);
    }
    // g'   (degree max(deg g - 1, 0))
    template <class S> vcp::bfem::poly1< S > dg() const {
        std::vector< S > a(static_cast<std::size_t>(std::max(degree(), 1)), S(0));
        for (int k = 1; k <= degree(); ++k) a[k - 1] = S(k) * coeff<S>(k);
        return vcp::bfem::poly1< S >::from_coeffs(a);
    }
    // s -> g'(s) s   (for ( g'[u^] u^, u^ ))
    template <class S> vcp::bfem::poly1< S > dg_times_s() const {
        std::vector< S > a(static_cast<std::size_t>(std::max(degree(), 1) + 1), S(0));
        for (int k = 1; k <= degree(); ++k) a[k] = S(k) * coeff<S>(k);
        return vcp::bfem::poly1< S >::from_coeffs(a);
    }
};

struct problem {
    int R_num, R_den;
    nonlinearity g;
    problem() : R_num(advection_field::R_num), R_den(advection_field::R_den), g() {}
};

// square and lshape: R = 27/4, g(s) = s^2
inline problem original() { return problem(); }

// cube: g(s) = 1 + s + s^2 - a s^3  (lambda = 1), a = a_num / a_den >= 0
inline problem cube(const int r_num, const int r_den, const int a_num, const int a_den) {
    problem pr;
    pr.R_num = r_num;
    pr.R_den = r_den;
    pr.g.original = false;
    pr.g.num[0] = 1;
    pr.g.num[1] = 1;
    pr.g.num[2] = 1;
    pr.g.num[3] = -a_num;
    pr.g.den[3] = a_den;
    return pr;
}

} // namespace model_problem

// ===========================================================================
// NEWTON STAGE (approximate; any rounding here is harmless because u^ only has
// to be SOME element of V_N -- the verified stage encloses whatever comes out).
// ===========================================================================
// D is the space dimension: 2 (square, lshape) or 3 (cube).
template < int D, typename _T, typename _PM, typename _SP >
struct ADVECTION2DFEM : public vcp::SpNewton< _T, _PM, _SP > {

    typedef vcp::bfem::fe_space< D, _T, _PM, _SP >          space_type;
    typedef vcp::bfem::dirichlet_reduction< _T, _PM, _SP >  reduction_type;
    typedef typename space_type::function_type              function_type;
    typedef vcp::bfem::poly_field< D, _T >                  field_type;

    int p;                                   // FEM degree: the k of P^k
    _T  h;                                   // mesh size (display only)
    int Number_of_elements;
    int Number_of_dof;

    std::unique_ptr< space_type >     Vh;
    std::unique_ptr< reduction_type > Dirichlet;
    // The mesh is generated in EXACT RATIONAL arithmetic and only then
    // converted: to _T here and to the interval type in the verified stage.
    // Generating it in double would place the split points by rounded
    // arithmetic, so a vertex meant to lie on a segment between two others need
    // not lie on it; the meshed region would differ from Omega by an
    // unquantified amount and V_N would not be a subspace of H^1_0(Omega).
    std::unique_ptr< vcp::bfem::mesh< D, vcp::bfem::rational > > Th_rat;
    std::unique_ptr< vcp::bfem::mesh< D, _T > >                  Th;

    // reduced LINEAR part  ( grad psi_j, grad psi_i ) - ( b . grad psi_j, psi_i )
    // (NOT symmetric: this is the whole point of the advection version)
    vcp::spmatrix< _T, _SP > DL;
    vcp::matrix< _T, _PM >   u;              // current iterate, reduced
    vcp::matrix< _T, _PM >   u_full;         // same, expanded with boundary zeros

    vcp::bfem::poly1< _T > f_u;              // g(s)  = s^2   (cube: the cubic g)
    vcp::bfem::poly1< _T > df_u;             // g'(s) = 2 s   (cube: its derivative)

    // corner grading only (display): the input vertex the mesh is graded
    // toward, and the shortest and the longest edge of the mesh
    int    grading_corner_vertex;
    double edge_length_min, edge_length_max;

    ADVECTION2DFEM()
        : p(0), h(_T(0)), Number_of_elements(0), Number_of_dof(0),
          f_u(make_square()), df_u(make_double()),
          grading_corner_vertex(-1), edge_length_min(0), edge_length_max(0) {}

    // ---- vcp::SpNewton hooks -------------------------------------------
    void setting_newton(vcp::matrix< _T, _PM >& uh) override {
        u = uh;
        u_full = Dirichlet->expand(uh);
    }

    // F(u) = DL * u - ( g(u_h), psi_i ),  DL = stiffness - convection
    vcp::matrix< _T, _PM > f() override {
        vcp::matrix< _T, _PM > uh2phi =
            Dirichlet->reduce(Vh->load(f_u, current_function(), p));
        return DL * u - uh2phi;
    }

    // F'(u) = DL - ( g'(u_h) psi_j, psi_i )
    vcp::spmatrix< _T, _SP > Df() override {
        vcp::spmatrix< _T, _SP > uhphiphi =
            Dirichlet->reduce(Vh->weighted_mass(df_u, current_function(), p));
        uhphiphi.finalize();
        return DL - uhphiphi;
    }

    // poly_field -> fe_function of degree m  (m >= f.total_degree()).  bfem has
    // no interpolation API, so b is built from its element-wise Bernstein
    // restriction with the write-once scatter of fe_space::elevate: every
    // element writes its own coefficients and the shared dofs agree because f
    // is a single global polynomial.
    function_type field_to_function(const field_type& f, const int m) {
        const vcp::bfem::dofmap< D >& dm = Vh->dofs(m);
        vcp::matrix< _T, _PM > c;
        c.zeros(Vh->ndof(m), 1);
        for (int e = 0; e < Vh->num_elements(); e++) {
            vcp::bfem::bpoly< D, _T > loc = f.restrict_to(*Th, e, m);
            for (int r = 0; r < dm.local_size(); r++)
                c(dm.global_dof(e, r), 0) = loc.coeff(r);
        }
        return Vh->function_from_coeffs(m, c);
    }

    // ---- the mesh, in EXACT RATIONAL arithmetic (two versions by dimension;
    // ---- only the one that is called is instantiated) ----------------------
    void build_rational_mesh(experiment_domain::dim<2>, const std::string& domain,
                             int mesh_h_num, int mesh_h_den,
                             const experiment_domain::corner_grading& grading) {
        typedef vcp::bfem::rational rat;
        // 1. the domain, vertices in EXACT RATIONAL arithmetic
        const vcp::bfem::polygon_domain< rat > Omega = experiment_domain::make(domain);

        // 2. triangulation in rational arithmetic
        vcp::bfem::meshgen_status< 2 > status;
        if (!grading.enabled) {
            Th_rat.reset(new vcp::bfem::mesh< 2, rat >(
                             vcp::bfem::generate_mesh(Omega, rat(mesh_h_num, mesh_h_den), status)));
        } else {
            // graded toward the re-entrant corner, then refined uniformly to h
            vcp::bfem::meshgen_adapt_spec< rat > spec;
            grading_corner_vertex = experiment_domain::reentrant_corner_vertex(Omega);
            spec.corner_vertex_ids.push_back(grading_corner_vertex);
            spec.sigma        = rat(grading.sigma_num, grading.sigma_den);
            spec.layers       = grading.layers;
            spec.grading_beta = rat(0);              // the default beta = 1 - sigma
            spec.use_delaunay = false;
            Th_rat.reset(new vcp::bfem::mesh< 2, rat >(
                             vcp::bfem::generate_mesh_adaptive(
                                 Omega, rat(mesh_h_num, mesh_h_den), spec, status)));
        }
    }
    void build_rational_mesh(experiment_domain::dim<3>, const std::string& domain,
                             int mesh_h_num, int mesh_h_den,
                             const experiment_domain::corner_grading& grading) {
        typedef vcp::bfem::rational rat;
        if (grading.enabled)
            throw std::invalid_argument("corner grading is not available in three dimensions");
        Th_rat.reset(new vcp::bfem::mesh< 3, rat >(
                         experiment_domain::uniform_mesh(experiment_domain::dim<3>(), domain,
                                                         rat(mesh_h_num, mesh_h_den))));
    }
    void measure_edge_lengths_of(experiment_domain::dim<2>) { measure_edge_lengths(); }
    void measure_edge_lengths_of(experiment_domain::dim<3>) {}

    // ---- set-up ---------------------------------------------------------
    // domain      : "square", "lshape" (D = 2) or "cube", "decaprism" (D = 3)
    // degree      : the k of P^k
    // mesh_h_num / mesh_h_den : the edge-length bound as the EXACT rational
    // grading     : corner grading (default: none -- the mesh of generate_mesh)
    // prob        : R and g (default: R = 27/4, g(s) = s^2)
    void first_execute(const std::string& domain, const int degree,
                       int mesh_h_num, int mesh_h_den,
                       const experiment_domain::corner_grading& grading
                           = experiment_domain::corner_grading(),
                       const model_problem::problem& prob = model_problem::original()) {
        p = degree;
        h = _T(mesh_h_num) / _T(mesh_h_den);
        if (!prob.g.original) {
            f_u  = prob.g.template g< _T >();
            df_u = prob.g.template dg< _T >();
        }

        // 1., 2. the domain and its triangulation in rational arithmetic, then converted
        build_rational_mesh(experiment_domain::dim<D>(), domain, mesh_h_num, mesh_h_den, grading);
        Th.reset(new vcp::bfem::mesh< D, _T >(
                     vcp::bfem::convert_mesh< _T >(*Th_rat)));
        if (grading.enabled) measure_edge_lengths_of(experiment_domain::dim<D>());

        // 3. P^p space and homogeneous Dirichlet reduction
        Vh.reset(new space_type(*Th, p));
        Number_of_elements = Vh->num_elements();
        Number_of_dof      = Vh->ndof(p);
        Dirichlet.reset(new reduction_type(Number_of_dof,
                                           Vh->dofs(p).boundary_dofs()));

        // 4. linear part (assembled once: it does not depend on u)
        std::array< field_type, D > bf;
        advection_field::make_b< _T >(bf, prob.R_num, prob.R_den);
        std::array< function_type, D > b = experiment_domain::array_of(
            experiment_domain::dim<D>(), Vh->zero_function(advection_field::B_DEGREE));
        for (int d = 0; d < D; ++d)
            b[d] = field_to_function(bf[d], advection_field::B_DEGREE);

        vcp::spmatrix< _T, _SP > CV = Dirichlet->reduce(Vh->convection(b, p));
        CV.finalize();
        DL = Dirichlet->reduce(Vh->stiffness(p));
        DL.finalize();
        DL -= CV;
        DL.finalize();
    }

    int reduced_size() const { return Dirichlet->reduced_size(); }
    // the i of "Convergence : i = ..." of the last solve_nls
    int newton_iterations() const { return this->iteration_newton; }

    function_type current_function() {
        return Vh->function_from_coeffs(p, u_full);
    }

    // ---- corner grading only ---------------------------------------------
    // Shortest and longest edge of the mesh.  The SQUARED lengths are compared
    // exactly in rational arithmetic; the two selected edges are then measured
    // in the converted mesh (display only).
    void measure_edge_lengths() {
        typedef vcp::bfem::rational rat;
        bool started = false;
        rat  min2(0), max2(0);
        int  mn[2] = { 0, 0 }, mx[2] = { 0, 0 };
        for (int e = 0; e < Th_rat->num_elements(); ++e) {
            const std::array< int, 3 >& el = Th_rat->element(e);
            for (int k = 0; k < 3; ++k) {
                const int a = el[k], b = el[(k + 1) % 3];
                const rat dx = Th_rat->vertex(a)[0] - Th_rat->vertex(b)[0];
                const rat dy = Th_rat->vertex(a)[1] - Th_rat->vertex(b)[1];
                const rat d2 = dx * dx + dy * dy;
                if (!started || d2 < min2) { min2 = d2; mn[0] = a; mn[1] = b; }
                if (!started || max2 < d2) { max2 = d2; mx[0] = a; mx[1] = b; }
                started = true;
            }
        }
        if (!started) throw std::runtime_error("corner grading: the mesh has no element");
        using std::sqrt;
        const _T ax = Th->vertex(mn[0])[0] - Th->vertex(mn[1])[0];
        const _T ay = Th->vertex(mn[0])[1] - Th->vertex(mn[1])[1];
        const _T bx = Th->vertex(mx[0])[0] - Th->vertex(mx[1])[0];
        const _T by = Th->vertex(mx[0])[1] - Th->vertex(mx[1])[1];
        edge_length_min = static_cast<double>(sqrt(ax * ax + ay * ay));
        edge_length_max = static_cast<double>(sqrt(bx * bx + by * by));
    }

    // Full coefficient vector (degree p, this mesh) of the control-point
    // approximation of a function w given on ANOTHER mesh of the same domain:
    // for every element e (vertices v_0, v_1, v_2) and every local rank r,
    //   alpha = coeff_registry<2>::indices(p).unrank(r)   (the multi-index of
    //           the local Bernstein coefficient r: the correspondence used by
    //           bpoly::coeff(r), dofmap::global_dof(e, r) and field_to_function),
    //   x_alpha = sum_i alpha_i v_i / p ,
    // and the coefficient is w(x_alpha), w being evaluated by fe_space::eval on
    // the first element of the source mesh whose barycentric coordinates of
    // x_alpha are all >= -1e-12.  A dof shared by several elements belongs to
    // the same point, so every element writes the same value.  Double
    // arithmetic, no accuracy claimed: the result is only the start of a
    // Newton iteration.  Boundary dofs are NOT cleared here (Dirichlet->reduce
    // drops them).
    vcp::matrix< _T, _PM > control_point_transfer(ADVECTION2DFEM& source,
                                                  const function_type& w) {
        const vcp::bfem::dofmap< 2 >& dm = Vh->dofs(p);
        const vcp::bfem::index_map< 2 >& im = vcp::bfem::coeff_registry< 2 >::indices(p);
        const vcp::bfem::mesh< 2, _T >& S = *source.Th;
        const _T tol = _T(-1e-12);
        vcp::matrix< _T, _PM > c;
        c.zeros(Vh->ndof(p), 1);
        for (int e = 0; e < Vh->num_elements(); e++) {
            const std::array< int, 3 >& el = Th->element(e);
            for (int r = 0; r < dm.local_size(); r++) {
                const vcp::bfem::multi_index< 2 > alpha = im.unrank(r);
                _T x = _T(0), y = _T(0);
                for (int i = 0; i < 3; i++) {
                    x += _T(alpha.a[i]) * Th->vertex(el[i])[0];
                    y += _T(alpha.a[i]) * Th->vertex(el[i])[1];
                }
                x /= _T(p);
                y /= _T(p);
                bool found = false;
                for (int s = 0; s < S.num_elements() && !found; s++) {
                    const std::array< int, 3 >& sl = S.element(s);
                    const _T x0 = S.vertex(sl[0])[0], y0 = S.vertex(sl[0])[1];
                    const _T x1 = S.vertex(sl[1])[0], y1 = S.vertex(sl[1])[1];
                    const _T x2 = S.vertex(sl[2])[0], y2 = S.vertex(sl[2])[1];
                    const _T det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
                    vcp::bfem::bary_point< 2, _T > lam;
                    lam[1] = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / det;
                    lam[2] = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / det;
                    lam[0] = _T(1) - lam[1] - lam[2];
                    if (lam[0] >= tol && lam[1] >= tol && lam[2] >= tol) {
                        c(dm.global_dof(e, r), 0) = source.Vh->eval(w, s, lam);
                        found = true;
                    }
                }
                if (!found) {
                    std::ostringstream m;
                    m.precision(17);
                    m << "control_point_transfer: the point (" << x << ", " << y
                      << ") is in no element of the source mesh";
                    throw std::runtime_error(m.str());
                }
            }
        }
        return c;
    }

private:
    static vcp::bfem::poly1< _T > make_square() {          // s^2
        std::vector< _T > a(3, _T(0));
        a[2] = _T(1);
        return vcp::bfem::poly1< _T >::from_coeffs(a);
    }
    static vcp::bfem::poly1< _T > make_double() {          // 2 s
        std::vector< _T > a(2, _T(0));
        a[1] = _T(2);
        return vcp::bfem::poly1< _T >::from_coeffs(a);
    }
};

// ===========================================================================
// VERIFIED STAGE
// ===========================================================================
namespace advection_schur_norm {

typedef kv::interval<double>                   ITYPE;
typedef vcp::pidblas                           IDENSE;
typedef vcp::spumar                            IAPPROX;
typedef vcp::spimats<double, IAPPROX, IDENSE>  ISPARSE;

// ===========================================================================
// Two-sided diagonal scaling of the saddle system (see "SADDLE SCALING" at
// the top).  d_i = 2^e_i with
//   s_i = mid(P_ii)                              (i < nr, P = A(0:nr-1, 0:nr-1))
//   s_i = sum_j mid(N_aj)^2 / mid(P_jj)          (i = nr + a, N = A(nr:, 0:nr-1))
//   e_i = round(-log2(s_i) / 2)                  (e_i = 0 if s_i <= 0 or not finite)
// The choice of D does not affect the validity of the enclosure.
// ===========================================================================
namespace saddle_scaling {

template <class SPM>
inline std::vector<int> exponents(const SPM& A, const long long nr) {
    const SPM C = A.as_csr();
    const auto& outer = C.outer_index();
    const auto& inner = C.inner_index();
    const auto& val = C.values();
    const long long n = static_cast<long long>(C.rowsize());
    std::vector<double> s(static_cast<std::size_t>(n), 0.0);
    for (long long i = 0; i < nr; ++i)
        for (long long k = outer[i]; k < outer[i + 1]; ++k)
            if (static_cast<long long>(inner[k]) == i) s[i] = mid(val[k]);
    for (long long i = nr; i < n; ++i)
        for (long long k = outer[i]; k < outer[i + 1]; ++k) {
            const long long j = static_cast<long long>(inner[k]);
            if (j < nr && s[j] > 0.0) { const double m = mid(val[k]); s[i] += m * m / s[j]; }
        }
    std::vector<int> e(static_cast<std::size_t>(n), 0);
    for (long long i = 0; i < n; ++i)
        if (s[i] > 0.0 && std::isfinite(s[i]))
            e[i] = static_cast<int>(std::lround(-0.5 * std::log2(s[i])));
    return e;
}

// D = diag(2^e_i) as a sparse matrix of point intervals
template <class SPM>
inline SPM diagonal(const std::vector<int>& e) {
    typedef typename SPM::index_type IX;
    const IX n = static_cast<IX>(e.size());
    std::vector<IX> rp(e.size() + 1), ci(e.size());
    std::vector<ITYPE> v(e.size());
    for (std::size_t i = 0; i < e.size(); ++i) {
        rp[i] = static_cast<IX>(i); ci[i] = static_cast<IX>(i);
        v[i] = ITYPE(std::ldexp(1.0, e[i]));
    }
    rp[e.size()] = n;
    SPM Dm;
    Dm.assign_csr(n, n, rp, ci, v);
    return Dm;
}

} // namespace saddle_scaling

// ---------------------------------------------------------------------------
// C_{s,2} (= C_p, the Poincare constant) and C_{s,4}: the embedding constants
//   || v ||_L2 <= C_{s,2} || v ||_H10 ,   || v ||_L4 <= C_{s,4} || v ||_H10
// of the domain chosen at run time.  They are COMPUTED at the start of every
// run from the vertices of the domain (compute_domain_constants below):
//
//   1. the same polygon is meshed with h_e = 1/64 -- a mesh of its own,
//      independent of the finite element mesh -- and
//      eigenvalue_lower_bounds_h01 gives a verified LOWER bound lambda_lb of
//      the first Dirichlet eigenvalue of -Delta;
//   2. C_{s,2} <= 1/sqrt(lambda_lb)      (poincare_constant_h01_bound);
//   3. C_{s,4} <= the smaller of the two bounds of the appendix of
//      Tanaka-Sekine-Mizuguchi-Oishi (JCAM 2017):
//        (A.2) sobolev_embedding_constant_h01_measure  (uses |Omega|),
//        (A.3) sobolev_embedding_constant_h01_spectrum (uses lambda_lb);
//   4. each upper bound is rounded UP to the grid 10^-4 and used as the exact
//      rational n/10000, the way the constants were used when they were
//      written into this file by hand.
//
// On the square this gives 2251/10000 and 3184/10000, the values that used to
// be written here (C_{s,2}: 1/(pi sqrt 2) = 0.22507907...; C_{s,4}: the value
// of Table I of Sekine-Nakao-Oishi, NOLTA 12(1) (2021) 41-74).
// ---------------------------------------------------------------------------
inline void reject_nan(const ITYPE& x, const char* what);    // defined below

const int CONSTANT_GRID_DEN = 10000;    // the grid 10^-4
const int CONSTANT_MESH_DEN = 64;       // h_e = 1/64  (two dimensions)
const int CONSTANT_MESH_DEN_3D = 4;     // h_e = 1/4   (three dimensions: the cube)

struct domain_constants {
    int    n_elements, n_vertices;      // of the h_e mesh
    ITYPE  measure;                     // |Omega| (enclosure)
    double lambda_lower;                // lambda_lb
    double cs2_raw;                     // upper bounds as computed
    double cs4_measure_raw;             // (A.2)
    double cs4_spectrum_raw;            // (A.3)
    double cs4_raw;                     // min of the two
    int    cs2_num, cs4_num;            // rounded up: n / CONSTANT_GRID_DEN
    double seconds;
    domain_constants()
        : n_elements(0), n_vertices(0), measure(0), lambda_lower(0), cs2_raw(0),
          cs4_measure_raw(0), cs4_spectrum_raw(0), cs4_raw(0),
          cs2_num(0), cs4_num(0), seconds(0) {}
};

// smallest integer n with n / CONSTANT_GRID_DEN >= upper.  The product is
// formed in interval arithmetic and its UPPER end is taken before the ceiling,
// so n / CONSTANT_GRID_DEN >= upper holds exactly.
inline int round_up_to_grid(double upper, const char* what) {
    if (!(upper > 0.0) || std::isinf(upper))
        throw vcp::verification_error(std::string("no positive finite upper bound of ") + what);
    const double scaled = (ITYPE(upper) * ITYPE(CONSTANT_GRID_DEN)).upper();
    const double n = std::ceil(scaled);
    if (!(n >= 1.0 && n <= 2147483647.0))
        throw vcp::verification_error(std::string("upper bound out of range: ") + what);
    return static_cast<int>(n);
}

// D = 2: square, lshape (h_e = 1/64).  D = 3: cube (h_e = 1/4).
template <int D>
inline domain_constants compute_domain_constants(const std::string& domain) {
    namespace C = vcp::bfem::constants;
    typedef vcp::bfem::rational rat;
    domain_constants dc;
    const int mesh_den = (D == 3 ? CONSTANT_MESH_DEN_3D : CONSTANT_MESH_DEN);
    const double t0 = progress::elapsed();
    progress::begin("constants");

    progress::begin("constants_lambda1");
    const vcp::bfem::mesh< D, rat > Th_rat =
        experiment_domain::uniform_mesh(experiment_domain::dim<D>(), domain, rat(1, mesh_den));
    const vcp::bfem::mesh< D, ITYPE > Th = vcp::bfem::convert_mesh< ITYPE >(Th_rat);
    dc.n_elements = Th.num_elements();
    dc.n_vertices = Th.num_vertices();
    dc.measure    = C::domain_measure< D, ITYPE >(Th);
    C::eigenvalue_report< ITYPE > rep;
    const std::vector< ITYPE > lb = C::eigenvalue_lower_bounds_h01< D, ITYPE >(Th, 1, &rep);
    reject_nan(lb[0], "lambda_1 lower bound");
    dc.lambda_lower = lb[0].lower();
    progress::end("constants_lambda1");

    progress::begin("constants_embedding");
    const ITYPE lambda_lb(dc.lambda_lower);
    dc.cs2_raw          = C::poincare_constant_h01_bound(lambda_lb).upper();
    dc.cs4_measure_raw  = C::sobolev_embedding_constant_h01_measure< D, ITYPE >(4, 1, dc.measure).upper();
    dc.cs4_spectrum_raw = C::sobolev_embedding_constant_h01_spectrum< D, ITYPE >(4, 1, lambda_lb, ITYPE(0)).upper();
    if (std::isnan(dc.cs4_measure_raw) || std::isnan(dc.cs4_spectrum_raw))
        throw vcp::verification_error("NaN in C_{s,4}");
    dc.cs4_raw = std::min(dc.cs4_measure_raw, dc.cs4_spectrum_raw);
    dc.cs2_num = round_up_to_grid(dc.cs2_raw, "C_{s,2}");
    dc.cs4_num = round_up_to_grid(dc.cs4_raw, "C_{s,4}");
    progress::end("constants_embedding");

    dc.seconds = progress::elapsed() - t0;
    const std::streamsize prec = std::cout.precision();
    std::cout.precision(17);
    std::cout << "constants mesh       : h_e = 1/" << mesh_den << " (exact rational), "
              << dc.n_elements << " elements, " << dc.n_vertices << " vertices" << std::endl;
    std::cout << "|Omega|              : [" << dc.measure.lower() << ", "
              << dc.measure.upper() << "]" << std::endl;
    std::cout << "lambda_1 lower bound : " << dc.lambda_lower << std::endl;
    std::cout << "C_s2 upper (raw)     : " << dc.cs2_raw << std::endl;
    std::cout << "C_s4 upper (A.2)     : " << dc.cs4_measure_raw << std::endl;
    std::cout << "C_s4 upper (A.3)     : " << dc.cs4_spectrum_raw << std::endl;
    std::cout << "C_s4 upper (raw)     : " << dc.cs4_raw << "  (route "
              << (dc.cs4_measure_raw <= dc.cs4_spectrum_raw ? "A.2" : "A.3") << ")" << std::endl;
    std::cout << "C_s2 (rounded up)    : " << dc.cs2_num << "/" << CONSTANT_GRID_DEN << std::endl;
    std::cout << "C_s4 (rounded up)    : " << dc.cs4_num << "/" << CONSTANT_GRID_DEN << std::endl;
    std::cout << "constants time [s]   : " << dc.seconds << std::endl;
    std::cout.precision(prec);
    progress::end("constants");
    return dc;
}

// ---------------------------------------------------------------------------
// NaN-safe reductions over interval enclosures.  A NaN endpoint is skipped
// silently by '<' / '>' comparisons, so the result would be a wrong bound
// rather than a failure; every reduction used for a claim therefore rejects it
// (vcp::verification_error: no claim).
// ---------------------------------------------------------------------------
inline void reject_nan(const ITYPE& x, const char* what) {
    if (std::isnan(x.lower()) || std::isnan(x.upper()))
        throw vcp::verification_error(std::string("NaN in ") + what);
}
// max_i sup[v_i] of an n x 1 interval vector (n >= 1)
inline double max_upper(const vcp::matrix<ITYPE, IDENSE>& v, const char* what) {
    double m = 0.0;
    for (int i = 0; i < v.rowsize(); ++i) {
        reject_nan(v(i, 0), what);
        if (i == 0 || v(i, 0).upper() > m) m = v(i, 0).upper();
    }
    return m;
}
// max_i inf[v_i]
inline double max_lower(const vcp::matrix<ITYPE, IDENSE>& v, const char* what) {
    double m = 0.0;
    for (int i = 0; i < v.rowsize(); ++i) {
        reject_nan(v(i, 0), what);
        if (i == 0 || v(i, 0).lower() > m) m = v(i, 0).lower();
    }
    return m;
}
// min_i inf[v_i]
inline double min_lower(const vcp::matrix<ITYPE, IDENSE>& v, const char* what) {
    double m = 0.0;
    for (int i = 0; i < v.rowsize(); ++i) {
        reject_nan(v(i, 0), what);
        if (i == 0 || v(i, 0).lower() < m) m = v(i, 0).lower();
    }
    return m;
}

// A := G^{-T} S G^{-1} for a symmetric S, by two verified solves with G^T.
// Both solves fail (vcp::verification_error) unless G is regular, so a
// successful call is itself a certificate that G is regular -- equivalently
// (lemma "T") that T is bijective.  No inverse of S is formed.
inline vcp::matrix<ITYPE, IDENSE>
adjoint_conjugate(const vcp::matrix<ITYPE, IDENSE>& G,
                  const vcp::matrix<ITYPE, IDENSE>& S) {
    const vcp::matrix<ITYPE, IDENSE> Gt = transpose(G);
    const vcp::matrix<ITYPE, IDENSE> U = lss(Gt, S);            // G^-T S
    vcp::matrix<ITYPE, IDENSE> A = transpose(lss(Gt, transpose(U)));  // (G^-T (G^-T S)^T)^T
    vcp::compsym(A);                                            // exact A is symmetric
    return A;
}

// ---------------------------------------------------------------------------
// Diagnostics of Y and Y~ (only when the environment variable ADV_DIAG_Y is
// exactly "1"; see "DIAGNOSTICS OF Y" at the top of this file).  Every line
// starts with "[diag] ".  Nothing here is used for a claim, and no object of
// the claimed computation is modified: the functions take const references and
// build their own temporaries.
// ---------------------------------------------------------------------------
namespace diag_y {

inline bool enabled() {
    const char* e = std::getenv("ADV_DIAG_Y");
    return e != 0 && std::string(e) == "1";
}

// diag_y::out() << "name : " << x;   writes "[diag] name : x" (17 digits) and
// flushes when the temporary dies.
struct out {
    std::ostringstream o;
    out() { o.precision(17); }
    template <class X> out& operator<<(const X& x) { o << x; return *this; }
    ~out() { std::cout << "[diag] " << o.str() << std::endl; }
};

// seconds spent in the diagnostics so far (accumulated over the two parts)
inline double& seconds() { static double s = 0.0; return s; }

struct stats {
    double max_abs_mid;
    double max_rad;
    double rad_inf_upper;      // upper bound of || rad ||_inf (row sums rounded up)
};

// mid / rad by vcp::midrad (the radius is rounded up); || rad ||_inf by norminf
// on the INTERVAL copy of rad, upper end (the same way as lower_bound_of_X).
inline stats mid_rad_stats(const vcp::matrix<ITYPE, IDENSE>& M,
                           vcp::matrix<double, vcp::pdblas>& Mm) {
    vcp::matrix<double, vcp::pdblas> Mr;
    vcp::midrad(M, Mm, Mr);
    stats s;
    s.max_abs_mid = 0.0;
    s.max_rad = 0.0;
    for (int i = 0; i < M.rowsize(); ++i)
        for (int j = 0; j < M.columnsize(); ++j) {
            const double a = std::abs(Mm(i, j));
            if (a > s.max_abs_mid) s.max_abs_mid = a;
            if (Mr(i, j) > s.max_rad) s.max_rad = Mr(i, j);
        }
    vcp::matrix<ITYPE, IDENSE> Mri = Mr;
    s.rad_inf_upper = norminf(Mri)(0).upper();
    return s;
}

inline double max_rad_of(const vcp::matrix<ITYPE, IDENSE>& M) {
    vcp::matrix<double, vcp::pdblas> Mm;
    return mid_rad_stats(M, Mm).max_rad;
}

inline double max_abs_mid_of(const vcp::matrix<ITYPE, IDENSE>& M) {
    vcp::matrix<double, vcp::pdblas> Mm;
    return mid_rad_stats(M, Mm).max_abs_mid;
}

// One symmetric interval matrix (Y or Y~): size, mid, rad, and the eigenvalues
// of mid by the double eigsym of vcp (LAPACK dsyev): floating point, NOT a
// claim -- the lines say "(float)".
inline stats report_matrix(const std::string& name, const vcp::matrix<ITYPE, IDENSE>& M) {
    vcp::matrix<double, vcp::pdblas> Mm;
    const stats s = mid_rad_stats(M, Mm);
    out() << name << " dimension : " << M.rowsize() << " x " << M.columnsize();
    out() << name << " max |mid| : " << s.max_abs_mid;
    out() << name << " max rad : " << s.max_rad;
    out() << name << " ||rad||_inf upper : " << s.rad_inf_upper;
    try {
        vcp::matrix<double, vcp::pdblas> E;
        eigsym(Mm, E);
        std::vector<double> ev(static_cast<std::size_t>(M.rowsize()));
        for (int i = 0; i < M.rowsize(); ++i) ev[static_cast<std::size_t>(i)] = E(i, i);
        std::sort(ev.begin(), ev.end());
        int below = 0;
        for (std::size_t i = 0; i < ev.size(); ++i) if (ev[i] < s.rad_inf_upper) ++below;
        out() << name << " eig(mid) min (float) : " << ev.front();
        out() << name << " eig(mid) max (float) : " << ev.back();
        out() << name << " eig(mid) count below ||rad||_inf upper (float) : " << below
              << " of " << ev.size();
        {
            out o;
            o << name << " eig(mid) smallest 5 (float) :";
            for (std::size_t i = 0; i < ev.size() && i < 5; ++i) o << " " << ev[i];
        }
    } catch (const std::exception& e) {
        out() << name << " eig(mid) (float) failed: " << e.what();
    }
    return s;
}

// Part 1: right after Y and Y~ are built.
inline void report_assembly(const vcp::matrix<ITYPE, IDENSE>& Y,
                            const vcp::matrix<ITYPE, IDENSE>& Yt,
                            const vcp::matrix<ITYPE, IDENSE>& Hh,
                            const vcp::matrix<ITYPE, IDENSE>& PHh,
                            const vcp::matrix<ITYPE, IDENSE>& Hht,
                            const vcp::matrix<ITYPE, IDENSE>& Kh,
                            const vcp::matrix<ITYPE, IDENSE>& Kht,
                            const vcp::matrix<ITYPE, IDENSE>& Sr) {
    const double t0 = progress::elapsed();
    report_matrix("Y", Y);
    report_matrix("Yt", Yt);
    {
        const vcp::matrix<ITYPE, IDENSE> T1 = transpose(Hh) * PHh;
        out() << "Y term transpose(Hh)*PHh max |mid| : " << max_abs_mid_of(T1);
    }
    {
        const vcp::matrix<ITYPE, IDENSE> T2 = transpose(Kh) * (Sr * Kh);
        out() << "Y term transpose(Kh)*(Sr*Kh) max |mid| : " << max_abs_mid_of(T2);
    }
    out() << "Hh max rad : "  << max_rad_of(Hh);
    out() << "Kh max rad : "  << max_rad_of(Kh);
    out() << "Hht max rad : " << max_rad_of(Hht);
    out() << "Kht max rad : " << max_rad_of(Kht);
    seconds() += progress::elapsed() - t0;
}

// Part 2: the reference value with Y^ := mid(Y) + t I, t an upper bound of
// || rad(Y) ||_inf, and the SAME A as the claimed computation; placed before
// the eigsymge of the second term so that it survives when that call throws.
inline void report_reference(const vcp::matrix<ITYPE, IDENSE>& Y,
                             const vcp::matrix<ITYPE, IDENSE>& A) {
    const double t0 = progress::elapsed();
    try {
        vcp::matrix<double, vcp::pdblas> Ym;
        const stats s = mid_rad_stats(Y, Ym);
        const ITYPE t(s.rad_inf_upper);
        vcp::matrix<ITYPE, IDENSE> Yh;
        Yh = Ym;                                               // point intervals
        for (int i = 0; i < Y.rowsize(); ++i) Yh(i, i) = ITYPE(Ym(i, i)) + t;
        vcp::compsym(Yh);
        out() << "Y-hat shift t (= ||rad(Y)||_inf upper) : " << s.rad_inf_upper;
        vcp::matrix<ITYPE, IDENSE> YhAYh = Yh * (A * Yh);
        vcp::compsym(YhAYh);
        vcp::matrix<ITYPE, IDENSE> Eh;
        eigsymge(YhAYh, Yh, Eh);
        const double lmax = max_upper(diag(Eh), "eigenvalues of (Yh A Yh, Yh)");
        out() << "lam_max(YhAYh,Yh) sup (reference) : " << lmax;
        if (lmax >= 0.0)
            out() << "sqrt of lam_max(YhAYh,Yh) sup, upper (reference) : "
                  << sqrt(ITYPE(lmax)).upper();
        else
            out() << "sqrt of lam_max(YhAYh,Yh) sup, upper (reference) : not available (negative)";
    } catch (const std::exception& e) {
        out() << "Y-hat reference failed: " << e.what();
    }
    seconds() += progress::elapsed() - t0;
    out() << "time [s] : " << seconds();
}

} // namespace diag_y

// make_y_hat(Y, Yh): Yh := mid(Y) + t I as point intervals (the diagonal is the
// interval sum mid(Y)_ii + t), symmetrized by vcp::compsym; returns t, the
// upper bound of || rad(Y) ||_inf (row sums rounded up).  Every symmetric
// member of the enclosure Y is <= Yh in the Loewner order (top of this file).
inline double make_y_hat(const vcp::matrix<ITYPE, IDENSE>& Y,
                         vcp::matrix<ITYPE, IDENSE>& Yh) {
    vcp::matrix<double, vcp::pdblas> Ym;
    const double t_up = diag_y::mid_rad_stats(Y, Ym).rad_inf_upper;   // rows rounded up
    const ITYPE t(t_up);
    Yh = Ym;                                               // point intervals
    for (int i = 0; i < Y.rowsize(); ++i) Yh(i, i) = ITYPE(Ym(i, i)) + t;
    vcp::compsym(Yh);
    return t_up;
}

struct schur_norm_bounds {
    // ---- SECOND term:  Theta (finite rank) --------------------------------
    bool   second_certified;
    ITYPE  second_upper;        // || Theta || <= second_upper.upper()
    bool   has_second_lower;
    ITYPE  second_lower;
    bool   has_rho_cert;
    ITYPE  rho_cert;            // sqrt(rho rho~), the certified overestimate factor
    ITYPE  lam_max_sup;         // max_i sup[lambda_i] of  Y A Y v = lam Y v
    bool   has_old_pencil;      // the reference route below succeeded
    ITYPE  old_pencil_upper;    // 1/sqrt(min_i inf[lambda_i]),  G Y~^-1 G^T v = lam Y v

    // ---- FIRST term -------------------------------------------------------
    bool   first_certified;
    ITYPE  first_upper;         // C_h * C2bar
    ITYPE  c_h;
    ITYPE  c_p;
    ITYPE  norm_b;              // || b ||_Linf  (esssup of the Euclidean norm)
    ITYPE  norm_divb;           // || div b ||_Linf
    ITYPE  norm_mult;           // || 2 u^ ||_Linf
    ITYPE  c1bar, c2bar, c1sbar, kbar;

    // ---- TOTAL ------------------------------------------------------------
    bool   has_total;
    ITYPE  total_upper;

    // ---- coercivity (numerical range) test --------------------------------
    // (S u, u) >= alpha ||u||^2,  alpha = 1 - nu - ||Theta||,
    // nu = min{ C_h^2 gamma, C_h C2bar }   (manuscript, (nuchoice)),
    // gamma = max{ ess sup ( m u^^{m-1} - (1/2) div b ), 0 }.
    // The skew part of the advection does not contribute to the diagonal, so
    // ||b||_inf does not appear; C_h^1 does not appear either.
    bool   has_coercive;
    ITYPE  gamma;               // one-sided sup, >= 0
    ITYPE  nu;                  // min{ C_h^2 gamma, C_h C2bar }, upper end
    ITYPE  alpha;               // lower endpoint is the claim
    ITYPE  sinv_upper;          // ||S^-1|| <= 1/alpha

    // ---- existence: Sekine-Nakao-Oishi, NOLTA 12(1) 41-74 (2021), Theorem 1
    // with L~^{-1} = F'[u^]^{-1} (m = 0); eta and the Lipschitz bound as in
    // Sekine's book, sections 7.2 and 7.3 (L = A^{-1} F'[u^], P_N = R_N):
    //   ||F'[u^]^{-1} F(u^)||_H10 <= eta
    //   ||F'[u^]^{-1} (F'[u^] - F'[u^ + v])|| <= K_L ||v||   for ||v||_H10 <= 2 eta,
    //   K_L = ||L^{-1}|| lip_N
    //   2 K_L eta < 1  =>  a solution u* with
    //     ||u* - u^||_H10 <= 2 eta / (1 + sqrt(1 - 2 K_L eta)) =: rho,
    //   unique in the closed ball of radius 2 eta.
    // The member K below is 2 K_L eta (= ||L^{-1}|| lip_N 2 eta).
    bool   has_newton;
    ITYPE  delta;               // >= ||(I-R_N) A^{-1} F(u^)||_H10 (equilibrated flux)
    ITYPE  res_N;               // ||T^{-1} R_N A^{-1} F(u^)||_H10
    ITYPE  res_CN;              // ||C T^{-1} R_N A^{-1} F(u^)||_H10
    ITYPE  tau_T;               // ||T^{-1}||_{B(V_N)}
    ITYPE  beta_B;              // ||T^{-1} B||_{B(V_perp, V_N)}
    ITYPE  beta_C;              // ||C T^{-1}||_{B(V_N, V_perp)}
    ITYPE  linv;                // ||L^{-1}||_{B(H10)}  (book, theorem 6.3.1)
    ITYPE  lip_N;               // ||A^{-1}(N'[u^+v]-N'[u^])|| <= lip_N ||v||
    ITYPE  eta, K, rho;
    // general g only (c3 != 0 or c2 != 1): lip_N = k_c2 + k_c3_u + k_c3_eta
    bool   general_K;
    ITYPE  u_l4;                // >= ||u^||_L4
    ITYPE  k_c2;                // 2 |c2| C_s4^2 C_s2
    ITYPE  k_c3_u;              // 6 |c3| ||u^||_L4 C_s4^3
    ITYPE  k_c3_eta;            // 6 |c3| C_s4^4 eta
    // three dimensions only: C_h^2 = kappa_h^2 + C_{0,h}^2 with the C_{0,h}^2 below
    bool   has_c0h;
    ITYPE  c0h_sq;              // >= max_K C_{k-1}(K)^2
    ITYPE  ch_sq;               // ritz_projection_error_constant_h01_sq(Th, k, c0h_sq)
    int    c0h_classes, c0h_from_dictionary, c0h_from_cache, c0h_computed;
    bool   original_g;          // g(s) = s^2 (labels of the printed lines)
    bool   exists;              // 2 K_L eta < 1 certified (K.upper() < 1)
    std::string newton_message; // why eta/K were not computed

    // ---- reference C_h route (WKN2020) ------------------------------------
    bool   has_ch_comparison;
    ITYPE  rho_L, rho_D;        // || Lam~^1/2 G^-1 Psi^1/2 ||, ... D^1/2 ...
    ITYPE  kappa_L;             // C_h C2bar (rho_L + 1)
    ITYPE  kappa_D_min;         // C_h (rho_D Kbar + C2bar)
    ITYPE  second_upper_ch_route;   // (A) C_h rho_L C2bar
    ITYPE  second_upper_ch_matrix;  // (B) matrix bound with Y,Y~ -> C_h^2 Lam,Lam~
    ITYPE  total_upper_ch_route;    // min(kappa_L, kappa_D_min)

    double psd_margin, psd_margin_tilde;
    double saddle_seconds_estimate;
    double dense_bytes_estimate;
    long long largest_dense_entries;
    double mesh_vertex_width;
    double uh_coeff_width;
    double b_coeff_width;
    int    ni, nr, nb, q;
    std::string message;

    schur_norm_bounds()
        : second_certified(false), second_upper(0),
          has_second_lower(false), second_lower(0),
          has_rho_cert(false), rho_cert(0), lam_max_sup(0),
          has_old_pencil(false), old_pencil_upper(0),
          first_certified(false), first_upper(0), c_h(0), c_p(0),
          norm_b(0), norm_divb(0), norm_mult(0),
          c1bar(0), c2bar(0), c1sbar(0), kbar(0),
          has_total(false), total_upper(0),
          has_coercive(false), gamma(0), nu(0), alpha(0), sinv_upper(0),
          has_newton(false), delta(0), res_N(0), res_CN(0), tau_T(0),
          beta_B(0), beta_C(0), linv(0), lip_N(0), eta(0), K(0), rho(0),
          general_K(false), u_l4(0), k_c2(0), k_c3_u(0), k_c3_eta(0),
          has_c0h(false), c0h_sq(0), ch_sq(0),
          c0h_classes(0), c0h_from_dictionary(0), c0h_from_cache(0), c0h_computed(0),
          original_g(true),
          exists(false), newton_message(),
          has_ch_comparison(false), rho_L(0), rho_D(0),
          kappa_L(0), kappa_D_min(0),
          second_upper_ch_route(0), second_upper_ch_matrix(0),
          total_upper_ch_route(0),
          psd_margin(0), psd_margin_tilde(0), saddle_seconds_estimate(0),
          dense_bytes_estimate(0), largest_dense_entries(0),
          mesh_vertex_width(0), uh_coeff_width(0), b_coeff_width(0),
          ni(0), nr(0), nb(0), q(0), message() {}
};

// ---------------------------------------------------------------------------
// assemble_eta_broken_coefficients
//
// Broken P_q coefficients of BOTH families, in one element loop:
//
//   eta~_i = f'[u^] psi_i     = b . grad psi_i + 2 u^ psi_i          -> Et
//   eta_i  = f'[u^]^* psi_i   = - b . grad psi_i - (div b) psi_i
//                               + 2 u^ psi_i                        -> E
//
// Broken fields are element private, so the local bpoly coefficients ARE the
// broken coefficients; no assembly race and no continuity constraint.
// b is restricted to the element by poly_field::restrict_to (exact rational
// coefficients in, interval enclosure out) and div b is formed element-wise by
// element_op::grad_component, so no separate symbolic differentiation is needed
// and the identity div b = 0 of this particular b is obtained as an enclosure
// of 0 rather than assumed.
//
// The element loop also accumulates, from the same local data,
//   nb2   >= sup_Omega |b|_2^2      (Bernstein convex hull of |b|^2)
//   ndivb >= || div b ||_Linf
//   nmult >= || 2 u^ ||_Linf        (general g: || g'(u^) ||_Linf)
// so that no separate pass over the mesh is needed for the C_h route.
//
// "2 u^" above is g'(u^) for g(s) = s^2, the original path.  For a general g
// (nl.original == false) g'(u^)|_e is composed in the Bernstein algebra
// (compose: exact products, so its coefficients are the Bernstein
// coefficients of the polynomial g'(u^) and bound it by the convex hull).
// ---------------------------------------------------------------------------
// w . (gradient of v) = sum_d w[d] * d v / d x_d   (gr: work space)
template <int D>
vcp::bfem::bpoly<D, ITYPE>
dot_gradient(vcp::bfem::element_op<D, ITYPE, IDENSE>& op,
             const std::array< vcp::bfem::bpoly<D, ITYPE>, D >& w,
             const vcp::bfem::bpoly<D, ITYPE>& v,
             std::array< vcp::bfem::bpoly<D, ITYPE>, D >& gr) {
    for (int d = 0; d < D; ++d) op.grad_component(v, d, gr[d]);
    vcp::bfem::bpoly<D, ITYPE> s = vcp::bfem::mul(w[0], gr[0]);
    for (int d = 1; d < D; ++d) s = vcp::bfem::add(s, vcp::bfem::mul(w[d], gr[d]));
    return s;
}

template <int D, class FS, class BS, class DR>
void assemble_eta_broken_coefficients(
        FS& fs, int p, int q, BS& bs, const DR& dr,
        const vcp::bfem::mesh<D, ITYPE>& Th,
        const std::array< vcp::bfem::poly_field<D, ITYPE>, D >& bf,
        const model_problem::nonlinearity& nl,
        const vcp::matrix<ITYPE, IDENSE>& uh_full,
        vcp::spmatrix<ITYPE, ISPARSE>& E,
        vcp::spmatrix<ITYPE, ISPARSE>& Et,
        ITYPE& nb2, ITYPE& ndivb, ITYPE& nmult, ITYPE& gamma_sup,
        double& b_coeff_width) {
    const vcp::bfem::dofmap<D>& fdm = fs.dofs(p);
    const int pb = advection_field::B_DEGREE;
    E.resize(bs.ndof(), dr.reduced_size());
    Et.resize(bs.ndof(), dr.reduced_size());
    nb2 = ITYPE(0); ndivb = ITYPE(0); nmult = ITYPE(0);
    bool gamma_started = false;
    gamma_sup = ITYPE(0);
    b_coeff_width = 0.0;

    vcp::bfem::element_op<D, ITYPE, IDENSE> op;
    vcp::bfem::bpoly<D, ITYPE> uloc, basis, t1, t2, divb, bsq, gp;
    std::array< vcp::bfem::bpoly<D, ITYPE>, D > gr;        // components of a gradient
    // g' (general g only; for g(s) = s^2 the factor 2 is written out below)
    const vcp::bfem::poly1<ITYPE> dg = nl.dg<ITYPE>();

    for (int e = 0; e < fs.num_elements(); ++e) {
        op.set_geometry(fs.geometry(e));

        // b|_e and div b|_e
        std::array< vcp::bfem::bpoly<D, ITYPE>, D > bl;
        for (int d = 0; d < D; ++d) {
            bl[d] = bf[d].restrict_to(Th, e, pb);
            for (int r = 0; r < bl[d].size(); ++r) {
                const double w = bl[d].coeff(r).upper() - bl[d].coeff(r).lower();
                if (w > b_coeff_width) b_coeff_width = w;
            }
        }
        for (int d = 0; d < D; ++d)
            op.grad_component(bl[d], d, gr[d]);     // d b_d / d x_d , degree pb-1
        divb = gr[0];
        for (int d = 1; d < D; ++d) divb = vcp::bfem::add(divb, gr[d]);
        for (int r = 0; r < divb.size(); ++r) {
            reject_nan(divb.coeff(r), "div b");
            const ITYPE v = ITYPE(mag(divb.coeff(r)));
            if (v.upper() > ndivb.upper()) ndivb = v;
        }
        // |b|^2 = sum_d b_d^2 : Bernstein coefficients bound it from above on e
        bsq = vcp::bfem::mul(bl[0], bl[0]);
        for (int d = 1; d < D; ++d)
            bsq = vcp::bfem::add(bsq, vcp::bfem::mul(bl[d], bl[d]));
        for (int r = 0; r < bsq.size(); ++r) {
            reject_nan(bsq.coeff(r), "|b|^2");
            const ITYPE v = ITYPE(bsq.coeff(r).upper());
            if (v.upper() > nb2.upper()) nb2 = v;
        }

        vcp::bfem::detail::rt_gather_fe(fdm, e, uh_full, uloc);   // u^|_e, degree p
        if (nl.original) {
            for (int r = 0; r < uloc.size(); ++r) {
                reject_nan(uloc.coeff(r), "u^");
                const ITYPE v = ITYPE(2) * ITYPE(mag(uloc.coeff(r)));
                if (v.upper() > nmult.upper()) nmult = v;
            }
        } else {
            for (int r = 0; r < uloc.size(); ++r) reject_nan(uloc.coeff(r), "u^");
            gp = vcp::bfem::compose(dg, uloc);                    // g'(u^)|_e
            for (int r = 0; r < gp.size(); ++r) {
                reject_nan(gp.coeff(r), "g'(u^)");
                const ITYPE v = ITYPE(mag(gp.coeff(r)));
                if (v.upper() > nmult.upper()) nmult = v;
            }
        }
        // one-sided Bernstein bound of the DIAGONAL coefficient
        //   c~ := m u^^{m-1} - (1/2) div b   (here 2 u^ - (1/2) div b),
        // for the coercivity test (manuscript, remark "numerical range"):
        // the SIGNED upper coefficient bounds sup_K c~ from above (convex hull),
        // no absolute value.  Degrees p and pb-1 differ, so elevate both.
        // (general g: g'(u^) - (1/2) div b with the composed g'(u^))
        {
            const int qd = nl.original ? std::max(p, pb - 1) : std::max(gp.degree(), pb - 1);
            const vcp::bfem::bpoly<D, ITYPE> ct = nl.original
                ? vcp::bfem::sub(vcp::bfem::elevate(
                                     vcp::bfem::scale(uloc, ITYPE(2)), qd),
                                 vcp::bfem::elevate(
                                     vcp::bfem::scale(divb, ITYPE(1) / ITYPE(2)), qd))
                : vcp::bfem::sub(vcp::bfem::elevate(gp, qd),
                                 vcp::bfem::elevate(
                                     vcp::bfem::scale(divb, ITYPE(1) / ITYPE(2)), qd));
            for (int r = 0; r < ct.size(); ++r) {
                reject_nan(ct.coeff(r), "gamma");
                const ITYPE v = ITYPE(ct.coeff(r).upper());
                if (!gamma_started || v.upper() > gamma_sup.upper()) {
                    gamma_sup = v; gamma_started = true;
                }
            }
        }

        for (int r = 0; r < fdm.local_size(); ++r) {
            const int gj = fdm.global_dof(e, r);
            const int rj = dr.to_reduced(gj);
            if (rj < 0) continue;                                  // boundary dof

            basis = vcp::bfem::bpoly<D, ITYPE>::zero(p);
            basis.coeff(r) = ITYPE(1);

            // bg := b . grad psi_r , degree pb + p - 1
            const vcp::bfem::bpoly<D, ITYPE> bg = dot_gradient<D>(op, bl, basis, gr);

            // mu := 2 u^ psi_r , degree 2p        (f'(s) = 2 s)
            // (general g: g'(u^) psi_r , degree (deg g) p)
            const vcp::bfem::bpoly<D, ITYPE> mu = nl.original
                ? vcp::bfem::scale(vcp::bfem::mul(uloc, basis), ITYPE(2))
                : vcp::bfem::mul(gp, basis);

            // dv := (div b) psi_r , degree pb - 1 + p
            const vcp::bfem::bpoly<D, ITYPE> dv = vcp::bfem::mul(divb, basis);

            t1 = vcp::bfem::add(vcp::bfem::elevate(bg, q),
                                vcp::bfem::elevate(mu, q));           // eta~
            t2 = vcp::bfem::sub(vcp::bfem::elevate(mu, q),
                                vcp::bfem::add(vcp::bfem::elevate(bg, q),
                                               vcp::bfem::elevate(dv, q)));  // eta

            for (int s = 0; s < bs.local_size(); ++s) {
                const int ga = bs.dofs().global_dof(e, s);
                Et.add(ga, rj, t1.coeff(s));
                E.add(ga, rj, t2.coeff(s));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// norm_lmax(G, Sl, Sr) : guaranteed UPPER bound of || Sl^{1/2} G^{-1} Sr^{1/2} ||_2
// for symmetric positive (semi)definite Sl and positive definite Sr, by the
// lambda_max form of the top of this file:
//   || Sl^{1/2} G^{-1} Sr^{1/2} ||_2^2 = lambda_max( Sr A Sr , Sr ),
//   A := G^{-T} Sl G^{-1}.
// PRECONDITION: the exact Sr is a GRAM matrix (hence positive semidefinite).
// eigsymge certifies only that every member of the enclosure of Sr is REGULAR
// (||Y B X - I|| < 1, imats.hpp); a regular positive semidefinite matrix is
// positive definite, so the two together give what the pencil needs.  Do not
// pass an Sr that is not a Gram matrix: eigsymge does not prove definiteness.
// For tau_TB the caller passes Y^ = mid(Y) + t I in place of the Gram matrix Y
// (make_y_hat): Y^ >= Y >= 0 in the Loewner order, so Y^ regular gives Y^
// positive definite, and the value is an upper bound of the one with Y.
// For tau_CT the caller passes X^ = mid(X~) + t I in place of X~ as Sl
// (X~ <= X^, so the value is an upper bound of the one with X~; Sl only
// stands on the left and needs no regularity).
// ---------------------------------------------------------------------------
// name only labels the progress line written before eigsymge.
inline ITYPE norm_lmax(const vcp::matrix<ITYPE, IDENSE>& G,
                       const vcp::matrix<ITYPE, IDENSE>& Sl,
                       const vcp::matrix<ITYPE, IDENSE>& Sr,
                       const char* name) {
    vcp::matrix<ITYPE, IDENSE> A = adjoint_conjugate(G, Sl);
    vcp::matrix<ITYPE, IDENSE> SAS = Sr * (A * Sr);
    vcp::compsym(SAS);
    vcp::matrix<ITYPE, IDENSE> Ev;
    progress::eig(name);
    eigsymge(SAS, Sr, Ev);                    // certifies Sr REGULAR (see above)
    const double lmax = max_upper(diag(Ev), "norm_lmax eigenvalues");
    if (!(lmax >= 0.0))
        throw vcp::verification_error("norm_lmax: negative lambda_max enclosure");
    return ITYPE(sqrt(ITYPE(lmax)).upper());
}

// ---------------------------------------------------------------------------
// assemble_residual_broken_coefficients : broken P_q coefficients of the
// nonlinear term at u^,
//   f(u^) = b . grad u^ + u^^2      (deg max(pb + p - 1, 2p) <= q)
// (general g: b . grad u^ + g(u^), deg max(pb + p - 1, (deg g) p) <= q),
// element by element as in assemble_eta_broken_coefficients (b from its exact
// rational coefficients, u^ as an interval enclosure).  Since
//   (I - R_N) A^{-1} F(u^) = (I - R_N) A^{-1} (A u^ - f(u^)) = - A_perp^{-1} f(u^)
// (u^ is in V_N), the residual constant delta of the book (section 7.2) is the
// H10 norm of A_perp^{-1} of this piecewise polynomial, which the SAME
// equilibrated flux machinery bounds without C_h (one more right hand side).
// ---------------------------------------------------------------------------
template <int D, class FS, class BS>
void assemble_residual_broken_coefficients(
        FS& fs, int p, int q, BS& bs,
        const vcp::bfem::mesh<D, ITYPE>& Th,
        const std::array< vcp::bfem::poly_field<D, ITYPE>, D >& bf,
        const model_problem::nonlinearity& nl,
        const vcp::matrix<ITYPE, IDENSE>& uh_full,
        vcp::matrix<ITYPE, IDENSE>& ef) {
    const vcp::bfem::dofmap<D>& fdm = fs.dofs(p);
    const int pb = advection_field::B_DEGREE;
    ef.zeros(bs.ndof(), 1);
    vcp::bfem::element_op<D, ITYPE, IDENSE> op;
    vcp::bfem::bpoly<D, ITYPE> uloc;
    std::array< vcp::bfem::bpoly<D, ITYPE>, D > gr;
    const vcp::bfem::poly1<ITYPE> gpoly = nl.g<ITYPE>();          // general g only
    for (int e = 0; e < fs.num_elements(); ++e) {
        op.set_geometry(fs.geometry(e));
        std::array< vcp::bfem::bpoly<D, ITYPE>, D > bl;
        for (int d = 0; d < D; ++d) bl[d] = bf[d].restrict_to(Th, e, pb);
        vcp::bfem::detail::rt_gather_fe(fdm, e, uh_full, uloc);   // u^|_e, degree p
        const vcp::bfem::bpoly<D, ITYPE> bg = dot_gradient<D>(op, bl, uloc, gr);
        const vcp::bfem::bpoly<D, ITYPE> sq = nl.original
            ? vcp::bfem::mul(uloc, uloc)                                    // g(u) = u^2
            : vcp::bfem::compose(gpoly, uloc);                              // general g(u)
        const vcp::bfem::bpoly<D, ITYPE> t =
            vcp::bfem::add(vcp::bfem::elevate(bg, q), vcp::bfem::elevate(sq, q));
        for (int s = 0; s < bs.local_size(); ++s)
            ef(bs.dofs().global_dof(e, s), 0) = t.coeff(s);
    }
}

// ---------------------------------------------------------------------------
// lower_bound_of_X: Xlo with Xlo <= X (Loewner), from
//
//     Jm (K + eps I)^{-1} Jm^T <= X,  Jm_ik = (eta_i, phi_k)_L2,
//                                     K_kl  = (phi_k, phi_l)_H10,
//     phi_k := (I - R_N) theta_k in V_perp, {theta_k} a basis of V_h^q ^ H^1_0.
//
// The SAME {phi_k} (hence the same K) is used for both families; the manuscript
// allows separate families, which would only make the lower bound sharper.
// QforJ is the matrix with (eta_i, psi_j) = (QforJ)_ij :  Q for the eta family
// and Q^T for the eta~ family (manuscript, (Q eta) identity).
//
// eps > 0 is not cosmetic: V_N is contained in V_h^q, so (I-R_N) kills an
// N-dimensional subspace and K is singular of rank m - N.
//
// Two things make the OUTPUT rigorous:
//   (i)  a member of the enclosure of Xlo need not be <= X.  The returned point
//        matrix is mid - ||rad||_inf I, Loewner-below the whole enclosure.
//   (ii) the caller needs a LOWER bound of lambda_max of the pencil formed with
//        the returned matrices, i.e. the largest of the INF endpoints of the
//        eigenvalue enclosures (not the sup).
// ---------------------------------------------------------------------------
template <class FS, class BS, class DR>
vcp::matrix<ITYPE, IDENSE>
lower_bound_of_X(FS& fs, int p, int q, BS& bs, const DR& dr,
                 const vcp::matrix<ITYPE, IDENSE>& Sr,
                 const vcp::matrix<ITYPE, IDENSE>& QforJ,
                 const vcp::spmatrix<ITYPE, ISPARSE>& Efam,
                 double eps_rel, double& psd_margin) {
    const int ni = dr.reduced_size();
    vcp::bfem::dirichlet_reduction<ITYPE, IDENSE, ISPARSE>
        drq(fs.ndof(q), fs.dofs(q).boundary_dofs());
    const int m = drq.reduced_size();

    // Tel: coefficients of psi_i elevated to degree q   (ndof(q) x ni)
    vcp::matrix<ITYPE, IDENSE> Tel;
    Tel.zeros(fs.ndof(q), ni);
    for (int i = 0; i < ni; ++i) {
        vcp::matrix<ITYPE, IDENSE> ei;
        ei.zeros(fs.ndof(p), 1);
        ei(dr.to_full(i), 0) = ITYPE(1);
        vcp::matrix<ITYPE, IDENSE> c =
            fs.elevate(fs.function_from_coeffs(p, ei), q).coeffs();
        for (int k = 0; k < fs.ndof(q); ++k) Tel(k, i) = c(k, 0);
    }
    vcp::spmatrix<ITYPE, ISPARSE> Sq = fs.stiffness(q);  Sq.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> Sqr = drq.reduce(Sq);  Sqr.finalize();
    vcp::matrix<ITYPE, IDENSE> Sqd;  Sqd = Sqr;                       // m x m
    vcp::matrix<ITYPE, IDENSE> Tr;   Tr.zeros(m, ni);
    for (int k = 0; k < m; ++k)
        for (int i = 0; i < ni; ++i) Tr(k, i) = Tel(drq.to_full(k), i);

    // R : coefficients of R_N theta_k ,  D R = T^T Sq
    progress::line("lower_bound_of_X lss_Sr (m = " + std::to_string(m) + ")");
    vcp::matrix<ITYPE, IDENSE> R = lss(Sr, transpose(Tr) * Sqd);      // ni x m
    // K = Sq - R^T D R      (Gram of phi_k = (I - R_N) theta_k)
    vcp::matrix<ITYPE, IDENSE> K = Sqd - transpose(R) * (Sr * R);
    vcp::compsym(K);
    // Jm = (eta_i, theta_k) - (QforJ R)_{ik}
    vcp::spmatrix<ITYPE, ISPARSE> Bp = vcp::bfem::assemble_mixed_mass(fs, q, bs);
    Bp.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> Bpr = drq.reduce_rows(Bp);  Bpr.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> BE = Bpr * Efam;  BE.finalize();    // m x ni
    vcp::matrix<ITYPE, IDENSE> BEd;  BEd = BE;
    vcp::matrix<ITYPE, IDENSE> Jm = transpose(BEd) - QforJ * R;       // ni x m

    double knorm = 0.0;
    for (int k = 0; k < m; ++k) {
        const double v = std::abs(K(k, k).upper());          // endpoint: exact
        if (v > knorm) knorm = v;
    }
    // any eps > 0 works for the theorem, so the rounding of knorm * eps_rel is
    // harmless -- but it must not underflow to 0.
    const double eps = std::max(knorm * eps_rel, std::numeric_limits<double>::min());
    for (int k = 0; k < m; ++k) K(k, k) = K(k, k) + ITYPE(eps);

    progress::line("lower_bound_of_X lss_K");
    vcp::matrix<ITYPE, IDENSE> Xlo = Jm * lss(K, transpose(Jm));
    vcp::compsym(Xlo);

    // Drop the enclosure to a POINT matrix Loewner-below every member of it.
    // vcp::midrad (kv::midrad entrywise) gives Xm, Xr with Xlo(i,j) contained
    // in [Xm(i,j) - Xr(i,j), Xm(i,j) + Xr(i,j)], the radius rounded UP.  Xm is
    // symmetric because Xlo is (compsym above).  ||Xr||_inf is taken by
    // norminf on the INTERVAL copy of Xr, so the row sums are accumulated in
    // interval arithmetic and only the upper end is used (norminf on the double
    // matrix would round to nearest).
    vcp::matrix<double, vcp::pdblas> Xm, Xr;
    vcp::midrad(Xlo, Xm, Xr);
    vcp::matrix<ITYPE, IDENSE> Xri = Xr;
    const ITYPE radinf = norminf(Xri)(0);
    vcp::matrix<ITYPE, IDENSE> Xdn;
    Xdn = Xm;                                                 // point intervals
    for (int i = 0; i < ni; ++i)
        Xdn(i, i) = ITYPE((ITYPE(Xm(i, i)) - radinf).lower()); // round DOWN
    vcp::compsym(Xdn);

    // Xdn is Loewner-below the enclosure by construction, but that does not make
    // it positive semidefinite, and the monotonicity corollary needs a square
    // root.  Verify Xdn >= 0 explicitly.
    {
        vcp::matrix<ITYPE, IDENSE> Ed;
        progress::line("eigsym Xdn_psd");
        eigsym(Xdn, Ed);
        const double lmin = min_lower(diag(Ed), "eigenvalues of Xdn");
        psd_margin = lmin;
        if (!(lmin >= 0.0)) Xdn.zeros(0, 0);   // signal: no valid lower bound
    }
    return Xdn;
}

// ---------------------------------------------------------------------------
// C_{0,h}^2 = max_K C_d(K)^2 of a tetrahedral mesh, d = k - 1, shape by shape
// (see "THE CUBE AND THE GENERAL g" at the top of this file).
//
// The similarity class of an element is the exact canonical key of the
// dictionary, constants::detail::dict_key_of<3> (squared edge lengths divided
// by the smallest, lexicographic minimum over the relabelings): two elements
// with the same key are similar, and C_d(K)^2 / h(K)^2 (h = the longest edge)
// is the same for similar elements.  For every class, in this order:
//   1. resolve_l2_projection_constant_sq<3,T>: the dictionary of the library;
//   2. the file ADV_C0H_CACHE (if given): a line "3 <d> [<key>] <decimal>";
//   3. ondemand_l2_projection_constant_sq<3,T> (minutes): its decimal_string is
//      the upper end of C_d^2/h^2 rounded UP in exact arithmetic by the
//      library.  The key printed in its ledger entry must be the key used
//      here (checked).  The line is appended to the cache file, the file is
//      read again and the string read back must be the one written.
// A string (from the file or just computed) becomes a number only through
// constant_from_string<ITYPE> (outward rounding), and for a computed class
// the value so read is checked to be >= the computed upper end.  Then
//   C_d(K)^2 <= (that value) * h(K)^2 ,  h(K)^2 the enclosure given by resolve,
// and the largest upper end over the elements is returned as a point interval.
// The library file dict/ondemand_3d.hpp is NOT written.
// ---------------------------------------------------------------------------
struct c0h_class {
    std::string key;            // "[a b c d e f]"
    int         elements;
    std::string source;         // "dictionary" | "cache" | "computed"
    std::string chat_sq_string; // decimal string (cache, computed) or ""
    double      chat_sq_upper;  // upper end of C_d^2 / h^2 as used
    double      seconds;        // time of the on-demand computation (computed only)
    ITYPE       chat_sq;
    c0h_class() : elements(0), chat_sq_upper(0), seconds(0), chat_sq(0) {}
};
struct c0h_result {
    ITYPE c0h_sq;                       // point interval: the upper bound
    std::vector< c0h_class > classes;   // in the order of first appearance
    int from_dictionary, from_cache, computed;
    std::string cache_path;             // "" when ADV_C0H_CACHE is not given
    c0h_result() : c0h_sq(0), from_dictionary(0), from_cache(0), computed(0) {}
};

// digits, one dot, digits -- the only form constant_from_string is given
inline bool is_plain_decimal(const std::string& t) {
    std::size_t dot = std::string::npos;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t[i] == '.') { if (dot != std::string::npos) return false; dot = i; }
        else if (!(t[i] >= '0' && t[i] <= '9')) return false;
    }
    return dot != std::string::npos && dot != 0 && dot + 1 != t.size();
}

// the cache file as a map "<d> [<key>]" -> decimal string.  A missing file is
// an empty map; a line that is not of the form above stops the run.
inline std::map< std::string, std::string > read_c0h_cache(const std::string& path) {
    std::map< std::string, std::string > m;
    std::ifstream in(path.c_str());
    if (!in) return m;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::size_t lb = line.find('['), rb = line.find(']');
        std::istringstream head(lb == std::string::npos ? std::string() : line.substr(0, lb));
        std::istringstream tail(rb == std::string::npos ? std::string() : line.substr(rb + 1));
        int dim = 0, d = -1;
        std::string value, extra;
        if (lb == std::string::npos || rb == std::string::npos || rb < lb
            || !(head >> dim >> d) || dim != 3 || d < 0
            || !(tail >> value) || (tail >> extra) || !is_plain_decimal(value))
            throw std::runtime_error("ADV_C0H_CACHE: malformed line in " + path + ": " + line);
        std::ostringstream k;
        k << d << " " << line.substr(lb, rb - lb + 1);
        m[k.str()] = value;
    }
    return m;
}

inline c0h_result tetrahedral_c0h_sq(const vcp::bfem::mesh<3, ITYPE>& Th, const int d) {
    namespace C = vcp::bfem::constants;
    c0h_result out;
    if (const char* e = std::getenv("ADV_C0H_CACHE")) out.cache_path = e;
    std::map< std::string, std::string > cache;
    if (!out.cache_path.empty()) cache = read_c0h_cache(out.cache_path);

    std::map< std::string, std::size_t > index;         // key -> position in out.classes
    bool   started = false;
    double worst = 0.0;
    for (int e = 0; e < Th.num_elements(); ++e) {
        const std::array<int, 4>& el = Th.element(e);
        ITYPE verts[4][3];
        std::array< std::array< C::detail::ep_rational, 3 >, 4 > rv;
        for (int i = 0; i < 4; ++i)
            for (int c = 0; c < 3; ++c) {
                verts[i][c] = Th.vertex(el[i])[c];
                rv[i][c] = C::detail::rational_of_point_interval<ITYPE>(verts[i][c]);
            }
        const C::detail::dict_key<3> key = C::detail::dict_key_of<3>(rv);
        std::string ks = "[";
        for (std::size_t k = 0; k < key.e.size(); ++k) ks += (k ? " " : "") + key.e[k].to_string();
        ks += "]";

        // h(K)^2 (always) and the dictionary value (if the class is served)
        const C::l2_projection_resolution<3, ITYPE> res =
            C::resolve_l2_projection_constant_sq<3, ITYPE>(verts, d);

        if (index.find(ks) == index.end()) {
            c0h_class cl;
            cl.key = ks;
            std::ostringstream ck;
            ck << d << " " << ks;
            if (res.ok) {
                cl.source  = "dictionary";
                cl.chat_sq = res.cd_sq_over_h_sq;
                ++out.from_dictionary;
            } else if (cache.find(ck.str()) != cache.end()) {
                cl.source         = "cache";
                cl.chat_sq_string = cache[ck.str()];
                cl.chat_sq        = C::constant_from_string<ITYPE>::get(cl.chat_sq_string.c_str());
                ++out.from_cache;
            } else {
                progress::line("C_0h ondemand begin (class " + ks + ", d = " + std::to_string(d) + ")");
                const double t0 = progress::elapsed();
                const C::l2_ondemand_result<ITYPE> od =
                    C::ondemand_l2_projection_constant_sq<3, ITYPE>(verts, d);
                cl.seconds = progress::elapsed() - t0;
                progress::line("C_0h ondemand end");
                if (!od.ok)
                    throw vcp::verification_error("C_0h: the on-demand computation did not finish");
                if (od.entry_text.find("key=" + ks + "\n") == std::string::npos)
                    throw vcp::verification_error("C_0h: the key of the on-demand entry is not " + ks);
                if (!is_plain_decimal(od.decimal_string))
                    throw vcp::verification_error("C_0h: unexpected decimal string " + od.decimal_string);
                cl.source         = "computed";
                cl.chat_sq_string = od.decimal_string;
                if (!out.cache_path.empty()) {
                    {
                        std::ofstream f(out.cache_path.c_str(), std::ios::app);
                        if (!f) throw std::runtime_error("ADV_C0H_CACHE: cannot write " + out.cache_path);
                        if (cache.empty() && f.tellp() == std::streampos(0))
                            f << "# 3 <d> [<similarity key>] <upper bound of C_d(K)^2 / h(K)^2,"
                                 " h = the longest edge; rounded up>\n";
                        f << "3 " << d << " " << ks << " " << cl.chat_sq_string << "\n";
                        f.flush();
                        if (!f) throw std::runtime_error("ADV_C0H_CACHE: write failed: " + out.cache_path);
                    }
                    // read the file again: the string must come back unchanged
                    cache = read_c0h_cache(out.cache_path);
                    if (cache.find(ck.str()) == cache.end() || cache[ck.str()] != cl.chat_sq_string)
                        throw std::runtime_error("ADV_C0H_CACHE: the line just written does not read back: "
                                                 + out.cache_path);
                    cl.chat_sq_string = cache[ck.str()];
                }
                cl.chat_sq = C::constant_from_string<ITYPE>::get(cl.chat_sq_string.c_str());
                reject_nan(cl.chat_sq, "C_0h (string read back)");
                reject_nan(od.chat_sq_raw_upper, "C_0h (on-demand value)");
                // the value read from the string must dominate the computed upper end
                if (!(cl.chat_sq.upper() >= od.chat_sq_raw_upper.upper()))
                    throw vcp::verification_error("C_0h: the decimal string is below the computed value");
                ++out.computed;
            }
            reject_nan(cl.chat_sq, "C_0h (class value)");
            if (!(cl.chat_sq.upper() > 0.0))
                throw vcp::verification_error("C_0h: no positive class value");
            cl.chat_sq_upper = cl.chat_sq.upper();
            index[ks] = out.classes.size();
            out.classes.push_back(cl);
        }
        c0h_class& cl = out.classes[index[ks]];
        ++cl.elements;
        const ITYPE val = cl.chat_sq * res.h_sq;
        reject_nan(val, "C_0h (element value)");
        if (!started || val.upper() > worst) { worst = val.upper(); started = true; }
    }
    if (!started) throw vcp::verification_error("C_0h: the mesh has no element");
    out.c0h_sq = ITYPE(worst);
    return out;
}

// C_h of the mesh.  Two dimensions: the function used from the beginning.
// Three dimensions: C_h^2 = kappa_h^2 + C_{0,h}^2 through
// ritz_projection_error_constant_h01_sq(Th, k, c0h_sq), and C_h the point
// interval of an upper bound of the square root of its upper end.
inline ITYPE ritz_constant(const vcp::bfem::mesh<2, ITYPE>& Th, const int p, schur_norm_bounds&) {
    return vcp::bfem::constants::ritz_projection_error_constant_h01<ITYPE, IDENSE, ISPARSE>(Th, p);
}
inline ITYPE ritz_constant(const vcp::bfem::mesh<3, ITYPE>& Th, const int p, schur_norm_bounds& out) {
    progress::begin("C_0h");
    const c0h_result c0 = tetrahedral_c0h_sq(Th, p - 1);
    out.c0h_sq              = c0.c0h_sq;
    out.c0h_classes         = static_cast<int>(c0.classes.size());
    out.c0h_from_dictionary = c0.from_dictionary;
    out.c0h_from_cache      = c0.from_cache;
    out.c0h_computed        = c0.computed;
    progress::value() << "  C_0h classes        : " << out.c0h_classes << " (d = " << (p - 1)
                      << "; dictionary " << c0.from_dictionary << ", cache " << c0.from_cache
                      << ", computed " << c0.computed << ")";
    progress::value() << "  C_0h cache file     : "
                      << (c0.cache_path.empty() ? std::string("(ADV_C0H_CACHE not set)") : c0.cache_path);
    for (std::size_t i = 0; i < c0.classes.size(); ++i) {
        const c0h_class& cl = c0.classes[i];
        progress::value() << "  C_0h class          : key " << cl.key << ", " << cl.elements
                          << " elements, " << cl.source << ", C_d^2/h^2 <= " << cl.chat_sq_upper
                          << (cl.chat_sq_string.empty() ? std::string() : " (string " + cl.chat_sq_string + ")")
                          << ", time [s] " << cl.seconds;
    }
    progress::value() << "  C_0h^2 (upper)      : " << out.c0h_sq.upper();
    progress::value() << "  C_0h (upper)        : " << sqrt(out.c0h_sq).upper();
    progress::end("C_0h");
    const ITYPE ch_sq = vcp::bfem::constants::ritz_projection_error_constant_h01_sq<ITYPE, IDENSE, ISPARSE>(
                            Th, p, out.c0h_sq);
    reject_nan(ch_sq, "C_h^2");
    if (!(ch_sq.upper() > 0.0)) throw vcp::verification_error("C_h^2: no positive upper bound");
    out.ch_sq   = ch_sq;
    out.has_c0h = true;
    progress::value() << "  C_h^2               : [" << ch_sq.lower() << ", " << ch_sq.upper() << "]";
    return ITYPE(sqrt(ITYPE(ch_sq.upper())).upper());
}

// ---------------------------------------------------------------------------
// verify_I_minus_S_bounds
// ---------------------------------------------------------------------------
template <int D, class APPROX_MATRIX>
inline schur_norm_bounds
verify_I_minus_S_bounds(const vcp::bfem::mesh<D, vcp::bfem::rational>& Th_rat,
                        const APPROX_MATRIX& uh_full_approx,
                        int p, bool with_first_term, bool with_ch_comparison,
                        bool with_lower_bound,
                        double memory_budget_bytes, double time_budget_seconds,
                        int cs2_upper_num, int cs4_upper_num,
                        const model_problem::problem& prob) {
    schur_norm_bounds out;
    const model_problem::nonlinearity& nl = prob.g;
    out.original_g = nl.original;
    // deg(eta_i)  = max( deg b + p - 1 , 2p )   (manuscript, "degrees")
    // (general g: max( deg b + p - 1 , (deg g) p ))
    const int pb = advection_field::B_DEGREE;
    const int q  = nl.original ? std::max(pb + p - 1, 2 * p)
                               : std::max(pb + p - 1, nl.degree() * p);
    out.q = q;
    progress::begin("mesh_and_spaces");

    // The mesh comes in as EXACT RATIONAL geometry; convert_mesh encloses it
    // once.  mesh_vertex_width = 0 means the geometry is represented exactly.
    vcp::bfem::mesh<D, ITYPE> Th = vcp::bfem::convert_mesh<ITYPE>(Th_rat);
    for (int v = 0; v < Th.num_vertices(); ++v)
        for (int d = 0; d < D; ++d) {
            const double w = Th.vertex(v)[d].upper() - Th.vertex(v)[d].lower();
            if (w > out.mesh_vertex_width) out.mesh_vertex_width = w;
        }

    vcp::bfem::fe_space<D, ITYPE, IDENSE, ISPARSE>     fs(Th, p);
    vcp::bfem::rt_space<D, ITYPE, IDENSE, ISPARSE>     rs(Th, q);
    vcp::bfem::broken_space<D, ITYPE, IDENSE, ISPARSE> bs(Th, q);
    vcp::bfem::dirichlet_reduction<ITYPE, IDENSE, ISPARSE>
        dr(fs.ndof(p), fs.dofs(p).boundary_dofs());

    out.ni = dr.reduced_size();
    out.nr = rs.ndof();
    out.nb = bs.ndof();
    progress::value() << "reduced V_N (ni)     : " << out.ni;
    progress::value() << "RT_" << q << " (nr)          : " << out.nr;
    progress::value() << "broken P_" << q << " (nb)     : " << out.nb;
    progress::end("mesh_and_spaces");
    if (out.ni <= 0) { out.message = "reduced V_N is empty"; return out; }

    // ---- FEASIBILITY GATE (must precede every dense allocation) ----------
    // A dense working set can be tens of GiB or more; on WSL the OOM killer
    // then takes down the whole VM (MEM gate).
    {
        typedef long long ll;
        const ll ni = out.ni, nr = out.nr, nb = out.nb, ns = nr + nb;
        // m <= ndof(q): size of V_h^q ^ H^1_0 in lower_bound_of_X (upper estimate)
        const ll nq = fs.ndof(q), mq = with_lower_bound ? nq : 0;
        // copies = how many of the block are alive at the same time
        struct { const char* name; ll entries; int copies; } dense[] = {
            { "saddle solution X (n x (2ni+1))",   ns * (2 * ni + 1), 1 },
            { "Hh, Hht (nr x ni)",                 nr * ni,           2 },
            { "PHh, PHht (nr x ni)",               nr * ni,           2 },
            { "Y, Yt (ni x ni)",                   ni * ni,           2 },
            { "Kh, Kht (ni x ni)",                 ni * ni,           2 },
            { "lss inverse (ni x ni)",             ni * ni,           1 },
            // lower_bound_of_X (one family at a time)
            { "Sq, K (m x m)",                     mq * mq,           2 },
            { "Tel (ndof(q) x ni)",                mq ? nq * ni : 0,  1 },
            { "Tr, R, Jm (m x ni)",                mq * ni,           3 }
        };
        const int nd = static_cast<int>(sizeof(dense) / sizeof(dense[0]));
        ll worst = 0;
        double bytes = 0;
        for (int k = 0; k < nd; ++k) {
            if (dense[k].entries > worst) worst = dense[k].entries;
            bytes += dense[k].copies * static_cast<double>(dense[k].entries) * sizeof(ITYPE);
        }
        out.dense_bytes_estimate  = bytes;
        out.largest_dense_entries = worst;
        progress::value() << "dense working set    : "
                          << bytes / (1024.0 * 1024.0 * 1024.0) << " GiB";
        // TIME gate.  The saddle system is solved by ONE multi-right-hand-side
        // verified lss with m = 2*ni right hand sides.  Its cost is that of one
        // single-right-hand-side solve, t1(n) (LU of mid(A), the row stream
        // over R, ||RA - I||), plus the per-column interval inner products
        // R_i . r_c over all rows, c * m * n^2.  MEASURED ON THE SQUARE on the
        // creator's machine (single thread, -O2, reference BLAS, _AP = vcp::spumar):
        //        n = nr+nb             :   552     1400     5520
        //        m = 2*ni              :    18       98      450
        //        t1(n), one A.solve    :  0.162    2.39     41.8   s
        //        whole lss(A, B, X)    :  0.351    8.54    473.6   s
        //        c = (lss - t1)/(m n^2):  3.44e-8  3.20e-8  3.15e-8 s
        // The model below takes t1(n) = 2.40 (n/1400)^2.9 and c = 3.5e-8; it is
        // >= the measurement at all three points (ratio 1.01, 1.07, 1.28), i.e.
        // errs on the safe side.  Beyond n = 5520 it is an EXTRAPOLATION, and on
        // another machine the constants differ.
        {
            const double dn = static_cast<double>(ns);
            const double dm = 2.0 * static_cast<double>(ni);
            const double t1 = 2.40 * std::pow(dn / 1400.0, 2.9);
            out.saddle_seconds_estimate = t1 + 3.5e-8 * dm * dn * dn;
            progress::value() << "saddle solve (est)   : "
                              << out.saddle_seconds_estimate / 3600.0 << " h  (one lss, "
                              << 2 * ni << " right hand sides)";
            if (out.saddle_seconds_estimate > time_budget_seconds) {
                std::ostringstream m;
                m << "estimated saddle solve (one lss, " << (2 * ni)
                  << " right hand sides, n = " << ns << ") "
                  << (out.saddle_seconds_estimate / 3600.0)
                  << " h exceeds the budget " << (time_budget_seconds / 3600.0)
                  << " h (2.40*(n/1400)^2.9 + 3.5e-8*m*n^2, fitted to three"
                  << " measured points; see the comment in the source)";
                out.message = m.str();
                return out;
            }
        }
        if (bytes > memory_budget_bytes) {
            std::ostringstream m;
            m << "estimated dense working set "
              << (bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB exceeds the budget "
              << (memory_budget_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB";
            out.message = m.str();
            return out;
        }
    }

    // u^ is read through the type-converting assignment of vcp::matrix, which
    // calls vcp::convert entrywise: an ENCLOSURE with directed rounding, never
    // a silent reinterpretation.  u^ only has to be SOME element of V_N, so a
    // nonzero coefficient width costs nothing -- every bound below then holds
    // for EVERY u^ in the enclosure.  uh_coeff_width = 2 max rad (display).
    vcp::matrix<ITYPE, IDENSE> uh_full;
    uh_full = uh_full_approx;
    {
        vcp::matrix<double, vcp::pdblas> ur;
        vcp::rad(uh_full, ur);
        out.uh_coeff_width = 2.0 * max(ur)(0);
    }
    // Every bound below assumes u^ in V_N, i.e. u^ = 0 at every boundary dof.
    {
        const std::vector<int> bd = fs.dofs(p).boundary_dofs();
        for (std::size_t k = 0; k < bd.size(); ++k) {
            const ITYPE& c = uh_full(bd[k], 0);
            if (!(c.lower() == 0.0 && c.upper() == 0.0)) {
                std::ostringstream m;
                m << "u^ is not in V_N: coefficient " << c << " at boundary dof "
                  << bd[k] << "; no bound is claimed";
                out.message = m.str();
                return out;
            }
        }
    }

    // b from its EXACT rational coefficients, as an interval poly_field
    std::array< vcp::bfem::poly_field<D, ITYPE>, D > bf;
    advection_field::make_b<ITYPE>(bf, prob.R_num, prob.R_den);

    progress::begin("materials");
    // ---- materials -------------------------------------------------------
    vcp::spmatrix<ITYPE, ISPARSE> S  = fs.stiffness(p);                        // D
    vcp::spmatrix<ITYPE, ISPARSE> Pm = rs.mass();                              // RT mass
    vcp::spmatrix<ITYPE, ISPARSE> Mm = bs.mass();                              // broken mass
    vcp::spmatrix<ITYPE, ISPARSE> Nm = vcp::bfem::assemble_div_mass(bs, rs);   // (div sigma_j, chi_i)
    S.finalize(); Pm.finalize(); Mm.finalize(); Nm.finalize();

    vcp::spmatrix<ITYPE, ISPARSE> Ssp = dr.reduce(S);  Ssp.finalize();
    vcp::matrix<ITYPE, IDENSE> Sr;  Sr = Ssp;
    vcp::compsym(Sr);

    // ---- the two families of right hand sides -----------------------------
    vcp::spmatrix<ITYPE, ISPARSE> E, Et;
    ITYPE nb2, ndivb, nmult, gamma_sup;
    assemble_eta_broken_coefficients<D>(fs, p, q, bs, dr, Th, bf, nl, uh_full,
                                        E, Et, nb2, ndivb, nmult, gamma_sup,
                                        out.b_coeff_width);
    E.finalize(); Et.finalize();

    // f(u^) as broken P_q coefficients (for the residual constant delta)
    vcp::matrix<ITYPE, IDENSE> ef;                   // nb x 1
    assemble_residual_broken_coefficients<D>(fs, p, q, bs, Th, bf, nl, uh_full, ef);

    // Q_ij = ( f'[u^] psi_j, psi_i ) = ( eta~_j, psi_i ) = sum_a B_ia Et_aj.
    // Building Q from Et instead of from fe_space::convection + weighted_mass
    // keeps Q and the flux right hand sides CONSISTENT by construction: they
    // are two contractions of the same coefficients.
    vcp::spmatrix<ITYPE, ISPARSE> Bp = vcp::bfem::assemble_mixed_mass(fs, p, bs);
    Bp.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> Bpr = dr.reduce_rows(Bp);  Bpr.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> Qsp = Bpr * Et;  Qsp.finalize();
    vcp::matrix<ITYPE, IDENSE> Qr;  Qr = Qsp;
    // NO compsym here: Q is NOT symmetric when b != 0.  This is the single
    // structural difference from the self-adjoint file.

    // Kh  = Sr^{-1} Qr^T : coefficients of u_h^(i)  = R_N A^{-1} eta_i   (D F  = Q^T)
    // Kht = Sr^{-1} Qr   : coefficients of u~_h^(i) = R_N A^{-1} eta~_i  (D F~ = Q)
    vcp::matrix<ITYPE, IDENSE> Kh  = lss(Sr, transpose(Qr));
    vcp::matrix<ITYPE, IDENSE> Kht = lss(Sr, Qr);
    progress::end("materials");

    // ---- equilibrated fluxes for BOTH families ---------------------------
    //   [P  N^T][H]   [   0   ]
    //   [N   0 ][L ] = [ -M E  ]
    // The second block row says (div sigma_i, chi_a) = -(eta_i, chi_a) for the
    // WHOLE broken basis, and div RT_q is exactly broken P_q (Brezzi-Fortin
    // (3.58), (3.67)-(3.73)), so -div sigma_i = eta_i holds EXACTLY -- not
    // merely for a projection of it.  The system matrix is the same for both
    // families; only the right hand sides differ, so all 2*ni right hand sides
    // [ -M E | -M E~ ] are passed to ONE multi-right-hand-side verified solve
    // lss(spmatrix, spmatrix, matrix).  spimats then shares, across all
    // columns, the LU of mid(A), the single row-streaming pass over R and the
    // bound ||RA - I||_inf; only the residual and R r_c are per column.  Each
    // column is bit-identical to the single right-hand-side A.solve(b_c)
    // (spimats.hpp, SPM-A2; MEASURED here: 6480/6480 and 90160/90160
    // enclosure endpoints identical at P^1 / P^2, h = 1/2).
    progress::begin("saddle_assembly");
    vcp::spmatrix<ITYPE, ISPARSE> MdE  = Mm * E;   MdE.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> MdEt = Mm * Et;  MdEt.finalize();

    vcp::matrix<ITYPE, IDENSE> Hh, PHh, Hht, PHht;
    vcp::matrix<ITYPE, IDENSE> hf;  // flux coefficients for the right hand side f(u^)
    {
        // saddle matrix [ P  N^T ; N  0 ] by sparse block concatenation
        vcp::spmatrix<ITYPE, ISPARSE> Znb;  Znb.zeros(out.nb, out.nb);
        const vcp::spmatrix<ITYPE, ISPARSE> A =
            vcp::vercat(vcp::horzcat(Pm, transpose(Nm)), vcp::horzcat(Nm, Znb));

        // right hand sides, SPARSE:  B = [ 0 ; -M E | -M E~ | -M e_f ]
        // (n x (2ni+1)), nonzero only in the broken rows nr .. nr+nb-1.  The
        // last column is the residual f(u^) (delta of the book, section 7.2).
        vcp::spmatrix<ITYPE, ISPARSE> Efs;  Efs = ef;          // nb x 1, dense -> sparse
        vcp::spmatrix<ITYPE, ISPARSE> Znr;  Znr.zeros(out.nr, 2 * out.ni + 1);
        const vcp::spmatrix<ITYPE, ISPARSE> B =
            vcp::vercat(Znr, -vcp::horzcat(MdE, MdEt, Mm * Efs));

        progress::end("saddle_assembly");

        // two-sided scaling (see "SADDLE SCALING" at the top):
        //   (D A D) Y = D B,  X = D Y
        const std::vector<int> se = saddle_scaling::exponents(A, static_cast<long long>(out.nr));
        const vcp::spmatrix<ITYPE, ISPARSE> Dm =
            saddle_scaling::diagonal< vcp::spmatrix<ITYPE, ISPARSE> >(se);
        vcp::spmatrix<ITYPE, ISPARSE> As = Dm * A * Dm;   As.finalize();
        vcp::spmatrix<ITYPE, ISPARSE> Bs = Dm * B;        Bs.finalize();
        progress::value() << "  saddle scaling exponent min/max : "
                          << *std::min_element(se.begin(), se.end()) << " "
                          << *std::max_element(se.begin(), se.end());
        saddle_record::dump(As);
        vcp::matrix<ITYPE, IDENSE> Y;                      // n x (2ni+1), dense
        progress::begin("saddle_lss");
        try {
            lss(As, Bs, Y);                                // verified, one call
        }
        catch (...) {
            saddle_record::report(As);                     // record, then the same exception
            throw;
        }
        progress::end("saddle_lss");
        saddle_record::report(As);
        vcp::matrix<ITYPE, IDENSE> X = Dm * Y;             // X = D Y, interval arithmetic
        if (saddle_record::stop_requested()) {
            progress::line("stopped after saddle_lss (ADV_STOP_AFTER_SADDLE)");
            throw saddle_record::stop_after_saddle();
        }
        progress::begin("Y_Yt_assembly");
        const int nr1 = out.nr - 1, ni = out.ni;
        Hh  = X({0, nr1}, {0, ni - 1});
        Hht = X({0, nr1}, {ni, 2 * ni - 1});
        hf  = X({0, nr1}, {2 * ni});
        PHh  = Pm * Hh;                                    // spmatrix x matrix
        PHht = Pm * Hht;

    }

    // ---- Y and Y~ ---------------------------------------------------------
    // Y_ij = (zeta_i, zeta_j), zeta_i = grad u_h^(i) - sigma_i.  The cross term
    // (grad u_h^(i), sigma_j) equals (Kh^T Sr Kh)_ij exactly (manuscript, lemma
    // "cross term", which holds verbatim on the tilde side with D F~ = Q), so
    // the three-block form collapses to a difference.
    vcp::matrix<ITYPE, IDENSE> Y  = transpose(Hh)  * PHh  - transpose(Kh)  * (Sr * Kh);
    vcp::matrix<ITYPE, IDENSE> Yt = transpose(Hht) * PHht - transpose(Kht) * (Sr * Kht);
    vcp::compsym(Y);    // Gram matrices: the exact ones ARE symmetric
    vcp::compsym(Yt);
    progress::end("Y_Yt_assembly");
    if (diag_y::enabled()) diag_y::report_assembly(Y, Yt, Hh, PHh, Hht, Kh, Kht, Sr);

    progress::begin("second_term");
    // ---- G = D - Q (NOT symmetric) ---------------------------------------
    vcp::matrix<ITYPE, IDENSE> Gm = Sr - Qr;

    // ---- || Theta ||^2 <= max_i sup[lambda_i],  Y A Y v = lam Y v ---------
    // A = G^{-T} Y~ G^{-1}.  An UPPER bound of the LARGEST eigenvalue is what is
    // needed; see the discussion at the top of this file for why the lambda_min
    // form of the manuscript is not usable numerically.  The two verified solves
    // with G^T certify that G is regular, i.e. that T is bijective.
    // Yh = Y^ := mid(Y) + t I is built once here and used again for tau_TB.
    // Xh = X^ := mid(X~) + t I (X~ = Yt) is built once here and used in place
    // of Yt on the left, here and for tau_CT (see the top of this file).
    vcp::matrix<ITYPE, IDENSE> Yh;
    double y_hat_t = 0.0;
    vcp::matrix<ITYPE, IDENSE> Xh;
    double x_hat_t = make_y_hat(Yt, Xh);
    {
        vcp::matrix<ITYPE, IDENSE> A = adjoint_conjugate(Gm, Xh);   // G^-T X^ G^-1
        vcp::matrix<ITYPE, IDENSE> Ev;
        if (diag_y::enabled()) diag_y::report_reference(Y, A);
        // Y-hat in place of Y, always (see the top of this file):
        //   || Theta ||^2 <= lam_max(Y A Y, Y) <= lam_max(Y^ A Y^, Y^).
        // eigsymge certifies Y^ regular; Y^ >= Y >= 0, hence Y^ is SPD.  If it
        // throws, the exception goes out (verification failed).
        y_hat_t = make_y_hat(Y, Yh);
        {
            vcp::matrix<ITYPE, IDENSE> YhAYh = Yh * (A * Yh);
            vcp::compsym(YhAYh);               // exact Y^ A Y^ is symmetric psd
            progress::eig("Yh");
            eigsymge(YhAYh, Yh, Ev);
        }
        const double lmax = max_upper(diag(Ev), "eigenvalues of (Yh A Yh, Yh)");
        if (!(lmax >= 0.0)) {
            out.message = "max_i sup[lambda_i] of (Y A Y, Y) is negative: "
                          "the enclosure is broken; no bound is claimed";
            return out;
        }
        out.lam_max_sup  = ITYPE(lmax);
        out.second_upper = ITYPE(sqrt(ITYPE(lmax)).upper());
        out.second_certified = true;
        out.message = "certified";
        progress::value() << "  Y-hat shift t        : " << y_hat_t;
        progress::value() << "  X-hat shift t        : " << x_hat_t;
        progress::value() << "  upper (matrix+flux) : " << out.second_upper.upper();
        progress::value() << "  lam_max(YAY,Y) sup   : " << out.lam_max_sup.upper();
    }
    progress::end("second_term");

    // ---- reference: the lambda_min form of the manuscript -----------------
    // Kept only so that the two can be compared; it is NOT used for the claim.
    progress::begin("lambda_min_form");
    try {
        vcp::matrix<ITYPE, IDENSE> W = Gm * lss(Yt, transpose(Gm));
        vcp::compsym(W);
        vcp::matrix<ITYPE, IDENSE> Ew;
        progress::eig("W_Y");
        eigsymge(W, Y, Ew);
        const double lmin = min_lower(diag(Ew), "lambda_min form");
        if (lmin > 0.0) {
            out.old_pencil_upper = ITYPE((ITYPE(1) / sqrt(ITYPE(lmin))).upper());
            out.has_old_pencil = true;
        }
    }
    catch (const std::exception&) { out.has_old_pencil = false; }
    if (out.has_old_pencil)
        progress::value() << "  lambda_min form      : " << out.old_pencil_upper.upper()
                          << "   [reference: manuscript form]";
    else
        progress::value() << "  lambda_min form      : no bound   [reference]";
    progress::end("lambda_min_form");

    // ---- optional lower bound and certified overestimate ------------------
    if (with_lower_bound) {
        progress::begin("second_term_lower");
        try {
            const vcp::matrix<ITYPE, IDENSE> Xdn =
                lower_bound_of_X(fs, p, q, bs, dr, Sr, Qr, E, 2.6e-6, out.psd_margin);
            const vcp::matrix<ITYPE, IDENSE> Xtdn =
                lower_bound_of_X(fs, p, q, bs, dr, Sr, transpose(Qr), Et, 2.6e-6,
                                 out.psd_margin_tilde);
            if (Xdn.rowsize() == 0 || Xtdn.rowsize() == 0)
                throw std::runtime_error("a lower point matrix is not positive "
                                         "semidefinite; no lower bound is claimed");

            // lower bound of || X~lo^{1/2} G^{-1} Xlo^{1/2} ||_2 : the same
            // lambda_max form with (Y, Y~) replaced by (Xlo, X~lo), but now a
            // LOWER bound of lambda_max is needed, i.e. the largest of the INF
            // endpoints.
            vcp::matrix<ITYPE, IDENSE> Al = adjoint_conjugate(Gm, Xtdn);
            vcp::matrix<ITYPE, IDENSE> XAX = Xdn * (Al * Xdn);
            vcp::compsym(XAX);
            vcp::matrix<ITYPE, IDENSE> El;
            // eigsymge certifies Xdn REGULAR; Xdn >= 0 was verified by
            // eigsym in lower_bound_of_X, so Xdn is positive definite.
            progress::eig("Xdn");
            eigsymge(XAX, Xdn, El);
            const double llo = max_lower(diag(El), "eigenvalues of (X A X, Xlo)");
            if (llo > 0.0) {
                out.second_lower = ITYPE(sqrt(ITYPE(llo)).lower());
                out.has_second_lower = true;
                progress::value() << "  lower               : " << out.second_lower.lower();
            }

            // certified overestimate factor sqrt(rho rho~),
            // rho = lam_max(Y, Xlo), rho~ = lam_max(Y~, X~lo)
            vcp::matrix<ITYPE, IDENSE> Er, Ert;
            progress::eig("Y_Xdn");
            eigsymge(Y,  Xdn,  Er);
            progress::eig("Yt_Xtdn");
            eigsymge(Yt, Xtdn, Ert);
            const ITYPE rmax (std::max(max_upper(diag(Er),  "rho"),  0.0));
            const ITYPE rtmax(std::max(max_upper(diag(Ert), "rho~"), 0.0));
            out.rho_cert = ITYPE(sqrt(rmax * rtmax).upper());
            out.has_rho_cert = true;
            progress::value() << "  sqrt(rho rho~) <=   : " << out.rho_cert.upper();
        }
        catch (const std::exception& e) {       // no claim; upper bound unaffected
            out.has_second_lower = false;
            out.has_rho_cert = false;
            progress::value() << "  lower bound of the 2nd term not available: " << e.what();
        }
        progress::value() << "  lambda_min(Xdn)      : " << out.psd_margin
                          << " / " << out.psd_margin_tilde << " (tilde)";
        progress::end("second_term_lower");
    }

    // ---- first term and the constants of the C_h route --------------------
    // C_2 (restricted to V_perp) and C_1^* are TRUE operator norms and are not
    // computable; the manuscript's computable upper bounds are used:
    //   C1bar  = ||b||_inf + C_p ||2u^||_inf
    //   C2bar  = ||b||_inf + C_h ||2u^||_inf
    //   C1sbar = ||b||_inf + C_p ||div b||_inf + C_p ||2u^||_inf
    //   Kbar   = min( C_p C2bar , C_h C1sbar )      <= K
    // Every product is formed in interval arithmetic and only the UPPER end is
    // kept: a plain double product rounds to nearest and could fall below the
    // true value, which would break the guarantee.
    if (with_first_term) {
        progress::begin("C_h");
        out.c_h = ritz_constant(Th, p, out);
        progress::value() << "  C_h                 : [" << out.c_h.lower()
                          << ", " << out.c_h.upper() << "]";
        progress::end("C_h");

        progress::begin("first_term");
        // C_p = C_{s,2}: computed from the domain and rounded up (compute_domain_constants)
        out.c_p = ITYPE(cs2_upper_num) / ITYPE(CONSTANT_GRID_DEN);

        out.norm_b    = ITYPE(sqrt(nb2).upper());
        out.norm_divb = ITYPE(ndivb.upper());
        out.norm_mult = ITYPE(nmult.upper());

        const ITYPE ch = ITYPE(out.c_h.upper());
        const ITYPE cp = ITYPE(out.c_p.upper());
        out.c1bar  = ITYPE((out.norm_b + cp * out.norm_mult).upper());
        out.c2bar  = ITYPE((out.norm_b + ch * out.norm_mult).upper());
        out.c1sbar = ITYPE((out.norm_b + cp * out.norm_divb
                                       + cp * out.norm_mult).upper());
        const ITYPE k1 = ITYPE((cp * out.c2bar).upper());
        const ITYPE k2 = ITYPE((ch * out.c1sbar).upper());
        out.kbar = ITYPE(std::min(k1.upper(), k2.upper()));

        out.first_upper = ITYPE((ch * out.c2bar).upper());     // C_h C2bar
        out.first_certified = true;
        if (out.second_certified) {
            out.total_upper = ITYPE((out.first_upper + out.second_upper).upper());
            out.has_total = true;
        }
        progress::value() << "  C_p (unit square)   : " << out.c_p.upper();
        progress::value() << "  ||b||_inf           : " << out.norm_b.upper();
        progress::value() << "  ||div b||_inf       : " << out.norm_divb.upper();
        progress::value() << (nl.original ? "  ||2 u^||_inf        : " : "  ||g'[u^]||_inf      : ")
                          << out.norm_mult.upper();
        progress::value() << "  C1bar / C2bar       : " << out.c1bar.upper()
                          << " / " << out.c2bar.upper();
        progress::value() << "  C1*bar / Kbar       : " << out.c1sbar.upper()
                          << " / " << out.kbar.upper();
        progress::value() << "  upper = C_h C2bar   : " << out.first_upper.upper();
        if (out.has_total)
            progress::value() << "  <= 1st + 2nd        : " << out.total_upper.upper();
        progress::end("first_term");
    }

    // ---- coercivity test ---------------------------------------------------
    if (with_first_term && out.second_certified) {
        progress::begin("coercivity");
        const ITYPE ch = ITYPE(out.c_h.upper());
        out.gamma = ITYPE(std::max(gamma_sup.upper(), 0.0));
        // nu = min{ C_h^2 gamma, C_h C2bar }   (manuscript, (nuchoice))
        const double nu1 = (ch * ch * out.gamma).upper();
        const double nu2 = out.first_upper.upper();            // C_h C2bar
        out.nu = ITYPE(std::min(nu1, nu2));
        const ITYPE a = ITYPE(1) - out.nu - out.second_upper;
        out.alpha = ITYPE(a.lower());                    // claim: lower endpoint
        if (out.alpha.lower() > 0.0) {
            out.sinv_upper = ITYPE((ITYPE(1) / out.alpha).upper());
            out.has_coercive = true;
        }
        progress::value() << "  gamma (one-sided)   : " << out.gamma.upper();
        progress::value() << "  C_h^2 gamma         : " << nu1;
        progress::value() << "  nu = min(C_h^2 gamma, C_h C2bar) : " << out.nu.upper();
        progress::value() << "  1 - mu (upper)      : " << (ITYPE(1) - out.alpha).upper();
        progress::value() << "  alpha               : " << out.alpha.lower();
        if (out.has_coercive)
            progress::value() << "  ||S^-1|| <=         : " << out.sinv_upper.upper();
        progress::end("coercivity");
    }

    // ---- existence: eta and K of Corollary 5.4.2 (book, sections 7.2, 7.3) --
    // Notation of the book, chapter 7, with X = H10, A = -Delta, N(u) = f(u),
    // L = A^{-1} F'[u^], P_N = R_N:
    //   T = R_N A^{-1} F'[u^]|_{V_N}        (coefficients: D^{-1} G),
    //   B = -R_N A^{-1} f'[u^]|_{V_perp},   C = -(I-R_N) A^{-1} f'[u^]|_{V_N},
    //   S = I - Xi - Theta.
    // ||S^{-1}|| <= 1/alpha from the coercivity test.  Since nu <= C_h C2bar,
    // alpha >= 1 - (C_h C2bar + ||Theta||), so this is never worse than the
    // 1/(1 - kappa) of the book with kappa = 1st + 2nd term.
    if (with_first_term && out.has_coercive) {
        try {
            const ITYPE s = out.sinv_upper;                         // ||S^{-1}||
            progress::begin("residuals");

            // delta >= ||A_perp^{-1} f(u^)||_H10 : Prager-Synge with the flux hf,
            //   delta^2 = hf^T P hf - kf^T D kf,  D kf = (f(u^), psi_i)
            // (the cross term equals kf^T D kf exactly, as for Y).
            const vcp::matrix<ITYPE, IDENSE> bfm = Bpr * ef;        // (f(u^), psi_i)
            const vcp::matrix<ITYPE, IDENSE> kf = lss(Sr, bfm);
            const ITYPE d2 = (transpose(hf) * (Pm * hf) - transpose(kf) * (Sr * kf))(0, 0);
            if (!(d2.upper() >= 0.0))
                throw vcp::verification_error("delta^2 enclosure is negative");
            out.delta = ITYPE(sqrt(ITYPE(std::max(d2.upper(), 0.0))).upper());

            // finite-dimensional residual: R_N A^{-1} F(u^) has coefficients
            // D^{-1} r with r_i = (grad u^, grad psi_i) - (f(u^), psi_i), and
            // T^{-1} of it has coefficients y = G^{-1} r.
            const vcp::matrix<ITYPE, IDENSE> ured = dr.reduce(uh_full);
            const vcp::matrix<ITYPE, IDENSE> y = lss(Gm, Sr * ured - bfm);
            {
                const ITYPE a = (transpose(y) * (Sr * y))(0, 0);
                const ITYPE c = (transpose(y) * (Yt * y))(0, 0);
                out.res_N  = ITYPE(sqrt(ITYPE(std::max(a.upper(), 0.0))).upper());
                // ||C z||^2 = y^T X~ y <= y^T Y~ y   (z = T^{-1} R_N A^{-1} F(u^))
                out.res_CN = ITYPE(sqrt(ITYPE(std::max(c.upper(), 0.0))).upper());
            }
            progress::value() << "  delta (flux)        : " << out.delta.upper();
            progress::value() << "  ||T^-1 g_N||        : " << out.res_N.upper();
            progress::value() << "  ||C T^-1 g_N||      : " << out.res_CN.upper();
            progress::end("residuals");

            // operator norms, all in the lambda_max form (no C_h):
            //   ||T^{-1} B||  = ||D^{1/2} G^{-1} X^{1/2}||  <= ||D^{1/2} G^{-1} Y^{1/2}||
            //   ||C T^{-1}||  = ||X~^{1/2} G^{-1} D^{1/2}|| <= ||Y~^{1/2} G^{-1} D^{1/2}||
            //   ||T^{-1}||    = ||D^{1/2} G^{-1} D^{1/2}||
            progress::begin("tau_T_TB_CT");
            // tau_TB: Y^ in place of Y on the right hand side (Y <= Y^, so
            // ||D^{1/2} G^{-1} Y^{1/2}|| <= ||D^{1/2} G^{-1} Y^^{1/2}||)
            progress::value() << "  tau_TB Y-hat shift t : " << y_hat_t;
            out.beta_B = norm_lmax(Gm, Sr, Yh, "tau_TB (Sr, Yh)");
            progress::value() << "  ||T^-1 B||          : " << out.beta_B.upper();
            // tau_CT: X^ in place of X~ (Yt) on the left (X~ <= X^, so
            // ||X~^{1/2} G^{-1} D^{1/2}|| <= ||X^^{1/2} G^{-1} D^{1/2}||)
            progress::value() << "  tau_CT X-hat shift t : " << x_hat_t;
            out.beta_C = norm_lmax(Gm, Xh, Sr, "tau_CT (Xh, Sr)");
            progress::value() << "  ||C T^-1||          : " << out.beta_C.upper();
            out.tau_T  = norm_lmax(Gm, Sr, Sr, "tau_T (Sr, Sr)");
            progress::value() << "  ||T^-1||            : " << out.tau_T.upper();
            progress::end("tau_T_TB_CT");

            // eta (book, section 7.2):
            //   eta^2 = ( ||T^-1 g_N|| + ||T^-1 B|| s (||C T^-1 g_N|| + delta) )^2
            //         + ( s (||C T^-1 g_N|| + delta) )^2
            progress::begin("eta");
            const ITYPE w  = s * (out.res_CN + out.delta);
            const ITYPE e1 = out.res_N + out.beta_B * w;
            out.eta = ITYPE(sqrt(e1 * e1 + w * w).upper());
            progress::value() << "  eta                 : " << out.eta.upper();
            progress::end("eta");

            // ||L^{-1}|| (book, theorem 6.3.1): 2-norm of the 2x2 matrix
            //   [ ||T^-1|| + ||T^-1 B|| s ||C T^-1||   ||T^-1 B|| s ]
            //   [ s ||C T^-1||                          s            ]
            progress::begin("K");
            {
                const ITYPE m11 = out.tau_T + out.beta_B * s * out.beta_C;
                const ITYPE m12 = out.beta_B * s;
                const ITYPE m21 = s * out.beta_C;
                const ITYPE m22 = s;
                const ITYPE pp = m11 * m11 + m21 * m21;
                const ITYPE qq = m12 * m12 + m22 * m22;
                const ITYPE rr = m11 * m12 + m21 * m22;
                // abs() before squaring keeps the lower end >= 0 when pp - qq
                // contains 0 (a plain product would go negative and kv's sqrt
                // would throw)
                const ITYPE d  = abs(pp - qq);
                const ITYPE r2 = abs(rr);
                const ITYPE lmax = (pp + qq + sqrt(d * d + ITYPE(4) * r2 * r2)) / ITYPE(2);
                out.linv = ITYPE(sqrt(lmax).upper());
            }

            // K_L and out.K = 2 K_L eta (book, section 7.3; NOLTA 2021, Theorem 1):
            //   ||F'[u^]^{-1}(F'[u^] - F'[u^+v])|| <= ||L^{-1}|| ||A^{-1}(N'[u^+v] - N'[u^])||.
            // N'[u^+v] w - N'[u^] w = 2 v w  (the advection term cancels), and
            //   ||A^{-1}(2 v w)||_H10 = sup_phi 2 (v w, phi)/||phi||_H10
            //                       <= 2 C_{s,4}^2 C_{s,2} ||v||_H10 ||w||_H10
            // (Hoelder with L4 x L4 x L2).  With ||v||_H10 <= 2 eta:
            // C_{s,4}, C_{s,2}: computed from the domain and rounded up
            // (compute_domain_constants)
            const ITYPE cs4 = ITYPE(cs4_upper_num) / ITYPE(CONSTANT_GRID_DEN);
            const ITYPE cs2 = ITYPE(cs2_upper_num) / ITYPE(CONSTANT_GRID_DEN);
            if (nl.num[3] == 0 && nl.num[2] == 1 && nl.den[2] == 1) {
                // c3 = 0, c2 = 1: the original formula (out.K = 2 K_L eta)
                out.lip_N = ITYPE((ITYPE(2) * cs4 * cs4 * cs2).upper());
                out.K = ITYPE((out.linv * out.lip_N * ITYPE(2) * out.eta).upper());
            } else {
                // general g of degree <= 3:
                //   N'[u^+v] w - N'[u^] w = ( 2 c2 v + 6 c3 u^ v + 3 c3 v^2 ) w ,
                // and by Hoelder (L4 x L4 x L2 for the first term, L4 x L4 x L4 x L4
                // for the other two), with ||v||_H10 <= 2 eta,
                //   ||A^{-1}( ... ) w||_H10
                //     <= ( 2|c2| C_s4^2 C_s2 + 6|c3| ||u^||_L4 C_s4^3 + 3|c3| C_s4^4 ||v|| ) ||v|| ||w||
                //     <= ( 2|c2| C_s4^2 C_s2 + 6|c3| ||u^||_L4 C_s4^3 + 6|c3| C_s4^4 eta ) 2 eta ||w|| .
                // ||u^||_L4^4 = int u^^4 = u^T l,  l_i = ( u^^3, psi_i )   (load, s -> s^3)
                std::vector<ITYPE> cb(4, ITYPE(0));
                cb[3] = ITYPE(1);
                const vcp::bfem::poly1<ITYPE> cube_poly = vcp::bfem::poly1<ITYPE>::from_coeffs(cb);
                const vcp::matrix<ITYPE, IDENSE> l3 =
                    fs.load(cube_poly, fs.function_from_coeffs(p, uh_full), p);
                const ITYPE u4 = (transpose(uh_full) * l3)(0, 0);
                reject_nan(u4, "int u^^4");
                out.u_l4 = ITYPE(sqrt(sqrt(ITYPE(std::max(u4.upper(), 0.0)))).upper());
                const ITYPE c2a = abs(nl.coeff<ITYPE>(2));
                const ITYPE c3a = abs(nl.coeff<ITYPE>(3));
                out.k_c2     = ITYPE((ITYPE(2) * c2a * cs4 * cs4 * cs2).upper());
                out.k_c3_u   = ITYPE((ITYPE(6) * c3a * out.u_l4 * cs4 * cs4 * cs4).upper());
                out.k_c3_eta = ITYPE((ITYPE(6) * c3a * cs4 * cs4 * cs4 * cs4 * out.eta).upper());
                out.lip_N = ITYPE((out.k_c2 + out.k_c3_u + out.k_c3_eta).upper());
                out.K = ITYPE((out.linv * out.lip_N * ITYPE(2) * out.eta).upper());
                out.general_K = true;
            }
            out.has_newton = true;
            // NOLTA 12(1) 2021, Theorem 1 with m = 0: 2 K_L eta < 1 (out.K is
            // 2 K_L eta), rho = 2 eta / (1 + sqrt(1 - 2 K_L eta))
            if (out.K.upper() < 1.0) {
                out.exists = true;
                out.rho = ITYPE((ITYPE(2) * out.eta / (ITYPE(1) + sqrt(ITYPE(1) - out.K))).upper());
            }
            progress::value() << "  ||L^-1||            : " << out.linv.upper();
            if (out.general_K) {
                progress::value() << "  ||u^||_L4           : " << out.u_l4.upper();
                progress::value() << "  K term 2|c2|Cs4^2Cs2 : " << out.k_c2.upper();
                progress::value() << "  K term 6|c3|u_L4Cs4^3: " << out.k_c3_u.upper();
                progress::value() << "  K term 6|c3|Cs4^4eta : " << out.k_c3_eta.upper();
                progress::value() << "  sum of the K terms  : " << out.lip_N.upper();
            } else
            progress::value() << "  2 C_s4^2 C_s2       : " << out.lip_N.upper();
            progress::value() << "  K (Lipschitz)      : " << (out.linv * out.lip_N).upper();
            progress::value() << "  2 K eta             : " << out.K.upper()
                              << (out.exists ? "  (2 K eta < 1)" : "  (2 K eta >= 1)");
            progress::end("K");
        }
        catch (const std::exception& e) {
            out.has_newton = false;
            out.newton_message = e.what();
            progress::value() << "  existence not computed: " << e.what();
        }
    }

    // ---- reference C_h route (WKN2020) ------------------------------------
    // rho_L = || Lam~^{1/2} G^{-1} Psi^{1/2} ||_2, rho_L^2 = lam_max(Lam~, G^T Psi^{-1} G)
    // rho_D = || Lam~^{1/2} G^{-1} D^{1/2}   ||_2, rho_D^2 = lam_max(Lam~, G^T D^{-1}   G)
    // kappa_L      = C_h C2bar (rho_L + 1)                       (Theorem 4)
    // kappa_D^min  = C_h (rho_D Kbar + C2bar)                    (improved (42))
    // Lam~ = Et^T M Et is the Gram matrix of eta~_i (the paper's E matrix; with
    // b_WKN = -b, c_WKN = -2u^ the sign cancels in the Gram).
    if (with_ch_comparison && out.first_certified) try {
        progress::begin("reference");
        vcp::spmatrix<ITYPE, ISPARSE> Psp = dr.reduce(fs.mixed_mass(p, p));
        Psp.finalize();
        vcp::matrix<ITYPE, IDENSE> Psi;  Psi = Psp;  vcp::compsym(Psi);

        vcp::spmatrix<ITYPE, ISPARSE> Lsp = transpose(Et) * MdEt;   // ni x ni
        Lsp.finalize();
        vcp::matrix<ITYPE, IDENSE> Lamt;  Lamt = Lsp;  vcp::compsym(Lamt);

        const ITYPE ch = ITYPE(out.c_h.upper());

        {   // rho_L
            vcp::matrix<ITYPE, IDENSE> GPiG = transpose(Gm) * lss(Psi, Gm);
            vcp::compsym(GPiG);
            vcp::matrix<ITYPE, IDENSE> Eo;
            progress::eig("GPiG");
            eigsymge(Lamt, GPiG, Eo);
            const double lmax = std::max(max_upper(diag(Eo), "rho_L"), 0.0);
            out.rho_L = ITYPE(sqrt(ITYPE(lmax)).upper());
        }
        {   // rho_D
            vcp::matrix<ITYPE, IDENSE> GDiG = transpose(Gm) * lss(Sr, Gm);
            vcp::compsym(GDiG);
            vcp::matrix<ITYPE, IDENSE> Eo;
            progress::eig("GDiG");
            eigsymge(Lamt, GDiG, Eo);
            const double lmax = std::max(max_upper(diag(Eo), "rho_D"), 0.0);
            out.rho_D = ITYPE(sqrt(ITYPE(lmax)).upper());
        }

        out.second_upper_ch_route = ITYPE((ch * out.rho_L * out.c2bar).upper());
        out.kappa_L     = ITYPE((out.first_upper + out.second_upper_ch_route).upper());
        out.kappa_D_min = ITYPE((ch * (out.rho_D * out.kbar + out.c2bar)).upper());
        out.total_upper_ch_route =
            ITYPE(std::min(out.kappa_L.upper(), out.kappa_D_min.upper()));
        out.has_ch_comparison = true;
        progress::value() << "  rho_L / rho_D       : " << out.rho_L.upper()
                          << " / " << out.rho_D.upper();
        progress::value() << "  (A) C_h route       : " << out.second_upper_ch_route.upper()
                          << "   [reference]";
        progress::value() << "  kappa_L             : " << out.kappa_L.upper() << "   [reference]";
        progress::value() << "  kappa_D^min         : " << out.kappa_D_min.upper() << "   [reference]";

        // (B) the same matrix bound with Y, Y~ replaced by their worst case
        // C_h^2 Lam, C_h^2 Lam~ : isolates how much of the gain comes from the
        // flux rather than from keeping the matrix structure.  Lam = E^T M E.
        vcp::spmatrix<ITYPE, ISPARSE> Lsp0 = transpose(E) * MdE;
        Lsp0.finalize();
        vcp::matrix<ITYPE, IDENSE> Lam;  Lam = Lsp0;  vcp::compsym(Lam);
        vcp::matrix<ITYPE, IDENSE> Wc = Gm * lss(Lamt, transpose(Gm));
        vcp::compsym(Wc);
        vcp::matrix<ITYPE, IDENSE> Ec;
        try {
            progress::eig("Lam");
            eigsymge(Wc, Lam, Ec);
            const double lmin = min_lower(diag(Ec), "(B)");
            if (lmin > 0.0) {
                // X <= C_h^2 Lam and X~ <= C_h^2 Lam~ give the extra factor C_h^2
                out.second_upper_ch_matrix =
                    ITYPE((ITYPE(out.c_h.upper()) * ITYPE(out.c_h.upper())
                           / sqrt(ITYPE(lmin))).upper());
            }
        }
        catch (const std::exception&) { /* (B) is a reference value only */ }
        progress::value() << "  (B) matrix + C_h    : " << out.second_upper_ch_matrix.upper()
                          << "   [reference]";
        progress::end("reference");
    }
    catch (const std::exception& e) {
        // reference values only: a failure here must not hide the claims above
        out.has_ch_comparison = false;
        progress::value() << "  reference values not available: " << e.what();
    }
    return out;
}

// ---------------------------------------------------------------------------
// NON-COERCIVITY OF THE LINEARIZATION  F'[u^] = -Delta - b . grad - 2 u^
//
//   q := ( F'[u^] u^, u^ ) = || grad u^ ||^2 - ( b . grad u^, u^ ) - 2 int u^3
//
// enclosed in interval arithmetic for the approximate solution u^ in V_N.  If
// the upper bound of q is negative, ( F'[u^] u, u ) >= c || u ||_H10^2 with
// c > 0 cannot hold for every u (it fails for u = u^), i.e. F'[u^] is NOT
// coercive.  With u^ = sum_i u_i psi_i (ALL dofs of P^p, the boundary ones
// included),
//   || grad u^ ||^2       = u^T K u,  K_ij = ( grad psi_j, grad psi_i )  stiffness(p)
//   ( b . grad u^, u^ )   = u^T C u,  C_ij = ( b . grad psi_j, psi_i )   convection(b, p)
//   int u^3               = u^T l,    l_i  = ( u^^2, psi_i )             load(s -> s^2, u^, p)
// which is the assembly of DL = K - C and of f() in ADVECTION2DFEM (row = test
// function i, column = trial function j); a quadratic form u^T C u does not
// depend on which of the two orientations C has.  The convection term vanishes
// for div b = 0 and u^ in H^1_0, but that is NOT used: it is enclosed as it is.
// The mesh is the exact rational one, enclosed once (convert_mesh), b comes
// from its exact rational coefficients, and the double coefficients of u^ are
// taken as points, so the three numbers are bounds for exactly this u^.
// ---------------------------------------------------------------------------
struct noncoercivity_bounds {
    ITYPE q;          // enclosure of ( F'[u^] u^, u^ )
    ITYPE h10sq;      // enclosure of || u^ ||_H10^2 = || grad u^ ||_L2^2
};

// General g (prob.g.original == false): the last term is ( g'[u^] u^, u^ )
// = u^T l with l_i = ( g'(u^) u^, psi_i ), load with s -> g'(s) s.
template <int D>
inline noncoercivity_bounds
enclose_linearization_form(const vcp::bfem::mesh<D, vcp::bfem::rational>& Th_rat,
                           const vcp::matrix<double, vcp::pdblas>& uh_full_approx,
                           const int p,
                           const model_problem::problem& prob)
{
    typedef vcp::bfem::fe_space<D, ITYPE, IDENSE, ISPARSE> space_type;
    typedef typename space_type::function_type             function_type;

    vcp::bfem::mesh<D, ITYPE> Th = vcp::bfem::convert_mesh<ITYPE>(Th_rat);
    space_type fs(Th, p);

    // u^ as point intervals (the type-converting assignment of vcp::matrix)
    vcp::matrix<ITYPE, IDENSE> u;
    u = uh_full_approx;
    const function_type uf = fs.function_from_coeffs(p, u);

    // b from its EXACT rational coefficients, restricted element by element
    // (the same construction as ADVECTION2DFEM::field_to_function)
    std::array< vcp::bfem::poly_field<D, ITYPE>, D > bf;
    advection_field::make_b<ITYPE>(bf, prob.R_num, prob.R_den);
    const int pb = advection_field::B_DEGREE;
    std::array<function_type, D> b = experiment_domain::array_of(
        experiment_domain::dim<D>(), fs.zero_function(pb));
    {
        const vcp::bfem::dofmap<D>& dm = fs.dofs(pb);
        for (int d = 0; d < D; ++d) {
            vcp::matrix<ITYPE, IDENSE> c;
            c.zeros(fs.ndof(pb), 1);
            for (int e = 0; e < fs.num_elements(); ++e) {
                vcp::bfem::bpoly<D, ITYPE> loc = bf[d].restrict_to(Th, e, pb);
                for (int r = 0; r < dm.local_size(); ++r)
                    c(dm.global_dof(e, r), 0) = loc.coeff(r);
            }
            b[d] = fs.function_from_coeffs(pb, c);
        }
    }

    std::vector<ITYPE> sq(3, ITYPE(0));
    sq[2] = ITYPE(1);                                        // s -> s^2
    const vcp::bfem::poly1<ITYPE> square = vcp::bfem::poly1<ITYPE>::from_coeffs(sq);

    vcp::spmatrix<ITYPE, ISPARSE> K = fs.stiffness(p);       K.finalize();
    vcp::spmatrix<ITYPE, ISPARSE> C = fs.convection(b, p);   C.finalize();
    const vcp::matrix<ITYPE, IDENSE> l = prob.g.original
        ? fs.load(square, uf, p)                                    // ( u^^2, psi_i )
        : fs.load(prob.g.template dg_times_s<ITYPE>(), uf, p);      // ( g'(u^) u^, psi_i )

    const vcp::matrix<ITYPE, IDENSE> Ku = K * u;
    const vcp::matrix<ITYPE, IDENSE> Cu = C * u;
    const ITYPE uKu = (transpose(u) * Ku)(0, 0);
    const ITYPE uCu = (transpose(u) * Cu)(0, 0);
    const ITYPE ul  = (transpose(u) * l)(0, 0);

    noncoercivity_bounds out;
    out.h10sq = uKu;
    if (prob.g.original) out.q = uKu - uCu - ITYPE(2) * ul;
    else                 out.q = uKu - uCu - ul;
    return out;
}

} // namespace advection_schur_norm

// ===========================================================================
namespace run_arguments {

inline bool parse_positive_int(const char* s, int& v) {
    if (s == 0 || *s == 0) return false;
    char* e = 0;
    errno = 0;
    const long x = std::strtol(s, &e, 10);
    if (errno != 0 || *e != 0 || x < 1 || x > INT_MAX) return false;
    v = static_cast<int>(x);
    return true;
}
inline bool parse_nonnegative_int(const char* s, int& v) {
    if (s == 0 || *s == 0) return false;
    char* e = 0;
    errno = 0;
    const long x = std::strtol(s, &e, 10);
    if (errno != 0 || *e != 0 || x < 0 || x > INT_MAX) return false;
    v = static_cast<int>(x);
    return true;
}
inline bool parse_finite_double(const char* s, double& v) {
    if (s == 0 || *s == 0) return false;
    char* e = 0;
    errno = 0;
    const double x = std::strtod(s, &e);
    if (errno != 0 || *e != 0 || std::isnan(x) || std::isinf(x)) return false;
    v = x;
    return true;
}
inline int usage(const char* prog) {
    std::cerr << "usage: " << prog
              << " [<domain> <k> <h_num> <h_den> <initial_value>"
                 " [<memory_budget_gib> <time_budget_hours>"
                 " [<sigma_num> <sigma_den> <layers>]]]\n"
                 "   or: cube|decaprism <k> <h_num> <h_den> <initial_value> <memory_budget_gib>"
                 " <time_budget_hours> <R_num> <R_den> <a_num> <a_den>\n"
                 "  domain        : square | lshape  (cube, decaprism: only in the second form)\n"
                 "  k             : FEM degree (positive integer)\n"
                 "  h_num h_den   : mesh size h = h_num/h_den (positive integers)\n"
                 "  initial_value : initial value of the Newton iteration (same for every unknown)\n"
                 "  memory_budget_gib time_budget_hours : positive numbers (default 8 and 3)\n"
                 "  sigma_num sigma_den layers : grading toward the re-entrant corner (1/2,1/2);\n"
                 "                  domain must be lshape, 0 < sigma_num < sigma_den (integers),\n"
                 "                  layers >= 0 (integer); without them the mesh is not graded\n"
                 "  R_num R_den   : cube: b = (R_num/R_den) [ -y+1/2, x-1/2, 0 ] (positive integers)\n"
                 "  a_num a_den   : cube: g(u) = 1 + u + u^2 - (a_num/a_den) u^3\n"
                 "                  (a_num >= 0, a_den > 0, integers)\n"
                 "no argument is the same as: square 2 1 2 40 8 3\n"
                 "environment: ADV_PRECISION = output precision, 1..17 (default 6)\n"
                 "             ADV_GRAPHICS_DIV = subdivisions per element of the graphics\n"
                 "                  output, 1..32 (default: not set, vertices only)\n"
                 "             ADV_C0H_CACHE = file that keeps the constants C_0h of the element\n"
                 "                  shapes between runs (cube only; default: not set)"
              << std::endl;
    return 2;
}

// what main() reads from the command line and the environment
struct settings {
    std::string domain;
    int    fem_degree, mesh_h_num, mesh_h_den;
    double memory_budget_gib, time_budget_hours, initial_value_arg;
    experiment_domain::corner_grading grading;
    model_problem::problem prob;        // R and g
    int    a_num, a_den;                // cube: a (display)
    int    base_precision;
    bool   graphics_div_given;
    int    graphics_div;
    bool   no_argument;
};

} // namespace run_arguments

// Start of the Newton iteration moved from the uniform mesh (corner grading,
// two dimensions only).
template <class NEWTON, class MATRIX>
MATRIX transferred_start(experiment_domain::dim<2>, NEWTON& N, NEWTON& Nu,
                         const MATRIX& uu, const int fem_degree) {
    return N.Dirichlet->reduce(
        N.control_point_transfer(
            Nu, Nu.Vh->function_from_coeffs(fem_degree, Nu.Dirichlet->expand(uu))));
}
template <class NEWTON, class MATRIX>
MATRIX transferred_start(experiment_domain::dim<3>, NEWTON&, NEWTON&, const MATRIX&, const int) {
    throw std::logic_error("corner grading is not available in three dimensions");
}

template <int D> int run(const run_arguments::settings& st);

int main(int argc, char** argv) {
    progress::origin();                        // start of the elapsed time

    // ---- discretization parameters (run-time arguments) -------------------
    // The verified stage solves the saddle system once, with 2*ni right hand
    // sides (see the TIME gate in verify_I_minus_S_bounds for its cost), so it
    // only runs on coarse discretizations.  The default (no argument) is the
    // setting II of the manuscript: Omega = (0,1)^2, V_N = V_h^2, h = 1/2,
    // N = 49.
    //
    // MEASURED ON THE SQUARE (Newton stage only, this b, initial value 40):
    //     p    h      ni    iterations   max|u^|
    //     1    1        1        5        53.3333
    //     1    1/2      9        6        37.6727
    //     2    1/2     49        7        29.7161   <- default
    //     2    1/3    225        8        29.3132
    std::string domain = "square";
    int  fem_degree = 2;                             // P^k
    int  mesh_h_num = 1, mesh_h_den = 2;             // h = num/den (exact)
    // Keep this WELL under the WSL ceiling in .wslconfig: exceeding it makes the
    // OOM killer take down the whole VM, not just this process.
    double memory_budget_gib  = 8.0;
    double time_budget_hours  = 3.0;

    // ---- initial value ---------------------------------------------------
    // u = 0 is also a solution, so the initial value decides the branch.
    // MEASURED ON THE SQUARE: 8 falls onto u = 0; 20/30/40 all reach the same
    // nontrivial solution.  On the L-shape the manuscript uses 27.
    double initial_value_arg = 40.0;

    // corner grading (arguments 8-10); without them nothing changes
    experiment_domain::corner_grading grading;

    // cube: R and a
    int cube_R_num = 0, cube_R_den = 0, cube_a_num = 0, cube_a_den = 1;
    model_problem::problem prob = model_problem::original();

    if (argc != 1 && argc != 6 && argc != 8 && argc != 11 && argc != 12)
        return run_arguments::usage(argv[0]);
    // the three dimensional domains (cube, decaprism) have exactly the form with
    // 11 arguments, and only they have it
    if (argc >= 2 && (experiment_domain::dimension(argv[1]) == 3) != (argc == 12))
        return run_arguments::usage(argv[0]);
    if (argc >= 6) {
        domain = argv[1];
        if (!experiment_domain::is_known(domain)
            || !run_arguments::parse_positive_int(argv[2], fem_degree)
            || !run_arguments::parse_positive_int(argv[3], mesh_h_num)
            || !run_arguments::parse_positive_int(argv[4], mesh_h_den)
            || !run_arguments::parse_finite_double(argv[5], initial_value_arg))
            return run_arguments::usage(argv[0]);
    }
    if (argc >= 8) {
        if (!run_arguments::parse_finite_double(argv[6], memory_budget_gib)
            || !run_arguments::parse_finite_double(argv[7], time_budget_hours)
            || !(memory_budget_gib > 0.0) || !(time_budget_hours > 0.0))
            return run_arguments::usage(argv[0]);
    }
    if (argc == 12) {
        if (!run_arguments::parse_positive_int(argv[8], cube_R_num)
            || !run_arguments::parse_positive_int(argv[9], cube_R_den)
            || !run_arguments::parse_nonnegative_int(argv[10], cube_a_num)
            || !run_arguments::parse_positive_int(argv[11], cube_a_den))
            return run_arguments::usage(argv[0]);
        prob = model_problem::cube(cube_R_num, cube_R_den, cube_a_num, cube_a_den);
    }
    if (argc == 11) {
        if (!run_arguments::parse_positive_int(argv[8], grading.sigma_num)
            || !run_arguments::parse_positive_int(argv[9], grading.sigma_den)
            || !run_arguments::parse_nonnegative_int(argv[10], grading.layers)
            || !(grading.sigma_num < grading.sigma_den) || domain != "lshape")
            return run_arguments::usage(argv[0]);
        grading.enabled = true;
    }

    // output precision: 6 (the stream default) unless ADV_PRECISION is given
    int base_precision = 6;
    if (const char* e = std::getenv("ADV_PRECISION")) {
        if (!run_arguments::parse_positive_int(e, base_precision) || base_precision > 17) {
            std::cerr << "ADV_PRECISION must be an integer from 1 to 17" << std::endl;
            return run_arguments::usage(argv[0]);
        }
    }
    std::cout.precision(base_precision);

    // subdivisions per element of the graphics output: only if ADV_GRAPHICS_DIV is given
    bool graphics_div_given = false;
    int graphics_div = 1;
    if (const char* e = std::getenv("ADV_GRAPHICS_DIV")) {
        if (!run_arguments::parse_positive_int(e, graphics_div) || graphics_div > 32) {
            std::cerr << "ADV_GRAPHICS_DIV must be an integer from 1 to 32" << std::endl;
            return run_arguments::usage(argv[0]);
        }
        graphics_div_given = true;
    }

    run_arguments::settings st;
    st.domain = domain;
    st.fem_degree = fem_degree;
    st.mesh_h_num = mesh_h_num;
    st.mesh_h_den = mesh_h_den;
    st.memory_budget_gib = memory_budget_gib;
    st.time_budget_hours = time_budget_hours;
    st.initial_value_arg = initial_value_arg;
    st.grading = grading;
    st.prob = prob;
    st.a_num = cube_a_num;
    st.a_den = cube_a_den;
    st.base_precision = base_precision;
    st.graphics_div_given = graphics_div_given;
    st.graphics_div = graphics_div;
    st.no_argument = (argc == 1);
    return experiment_domain::dimension(domain) == 3 ? run<3>(st) : run<2>(st);
}

// Everything after the command line: D = 2 (square, lshape) or D = 3 (cube).
template <int D>
int run(const run_arguments::settings& st) {
    typedef double                TYPE;
    typedef vcp::pdblas           POLICY;      // dense policy  (vectors)
    typedef vcp::spcmodumar       SPPOLICY;    // sparse policy (Jacobian)

    int exit_code = 0;   // 1 when the verification is aborted by an exception

    const std::string& domain = st.domain;
    const int  fem_degree = st.fem_degree;
    const int  mesh_h_num = st.mesh_h_num, mesh_h_den = st.mesh_h_den;
    const bool verified_stage     = true;
    const bool with_first_term    = true;
    const bool with_ch_comparison = true;
    const bool with_lower_bound   = true;
    const double memory_budget_gib = st.memory_budget_gib;
    const double time_budget_hours = st.time_budget_hours;
    const experiment_domain::corner_grading& grading = st.grading;
    const model_problem::problem& prob = st.prob;
    const int  base_precision = st.base_precision;
    const bool graphics_div_given = st.graphics_div_given;
    const int  graphics_div = st.graphics_div;
    const bool cube = (D == 3);
    const TYPE initial_value = TYPE(st.initial_value_arg);

    std::cout << "arguments            : " << domain << " " << fem_degree << " "
              << mesh_h_num << " " << mesh_h_den << " " << initial_value << " "
              << memory_budget_gib << " " << time_budget_hours;
    if (grading.enabled)
        std::cout << " " << grading.sigma_num << " " << grading.sigma_den << " " << grading.layers;
    if (cube)
        std::cout << " " << prob.R_num << " " << prob.R_den << " " << st.a_num << " " << st.a_den;
    std::cout << (st.no_argument ? "  (defaults: no argument given)" : "") << std::endl;
    std::cout << "domain               : " << experiment_domain::description(domain) << std::endl;
    std::cout << "initial value        : " << initial_value << std::endl;

    // ---- C_{s,2} and C_{s,4} of the domain ---------------------------------
    advection_schur_norm::domain_constants dc;
    try {
        dc = advection_schur_norm::compute_domain_constants<D>(domain);
    }
    catch (const std::exception& e) {
        std::cout << "aborted (constants): " << e.what() << std::endl;
        return 1;
    }

    ADVECTION2DFEM< D, TYPE, POLICY, SPPOLICY > N;

    progress::begin("newton");
    vcp::time.tic();
    if (!grading.enabled) {
        N.first_execute(domain, fem_degree, mesh_h_num, mesh_h_den, grading, prob);
    } else {
        N.first_execute(domain, fem_degree, mesh_h_num, mesh_h_den, grading, prob);
        std::cout << "corner grading       : sigma = " << grading.sigma_num << "/" << grading.sigma_den
                  << ", layers = " << grading.layers
                  << ", beta = 1 - sigma, corner = (1/2,1/2) (input vertex "
                  << N.grading_corner_vertex << ")" << std::endl;
        std::cout << "edge length (min)    : " << N.edge_length_min << std::endl;
        std::cout << "edge length (max)    : " << N.edge_length_max << std::endl;
    }
    std::cout << "P^" << fem_degree << ",  h = " << mesh_h_num << "/" << mesh_h_den
              << " (exact rational)" << std::endl;
    if (!cube) {
        std::cout << "b                    : R [ -y+1/2, x-1/2 ],  R = "
                  << advection_field::R_num << "/" << advection_field::R_den
                  << " (exact rational)" << std::endl;
    } else {
        std::cout << "b                    : R [ -y+1/2, x-1/2, 0 ],  R = "
                  << prob.R_num << "/" << prob.R_den << " (exact rational)" << std::endl;
        std::cout << "g                    : g(u) = 1 + u + u^2 - a u^3,  a = "
                  << st.a_num << "/" << st.a_den << " (exact rational);  c0, c1, c2, c3 = ";
        for (int k = 0; k < 4; ++k)
            std::cout << (k ? ", " : "") << prob.g.num[k] << "/" << prob.g.den[k];
        std::cout << ";  deg g = " << prob.g.degree() << std::endl;
        std::cout << "hypercircle degree q : "
                  << std::max(advection_field::B_DEGREE + fem_degree - 1, prob.g.degree() * fem_degree)
                  << "  ( = max(p_b + k - 1, (deg g) k),  p_b = " << advection_field::B_DEGREE
                  << " )" << std::endl;
    }
    std::cout << "Number of elements   : " << N.Number_of_elements << std::endl;
    std::cout << "Number of dof        : " << N.Number_of_dof << std::endl;
    std::cout << "Number of unknowns   : " << N.reduced_size() << std::endl;
    vcp::time.toc();

    vcp::matrix< TYPE, POLICY > uh;
    uh.zeros(N.reduced_size(), 1);
    for (int i = 0; i < uh.rowsize(); i++) uh(i, 0) = initial_value;

    N.setting_newton_tol(512);

    vcp::time.tic();
    uh = N.solve_nls(uh);
    vcp::time.toc();

    // ---- corner grading only: the start of the Newton iteration -----------
    // (see "CORNER GRADING" at the top of this file)
    if (grading.enabled) {
        if (N.is_convergence()) {
            std::cout << "newton start         : constant " << initial_value << std::endl;
        } else {
            // 1. the same problem on the uniform mesh, from the same constant
            progress::begin("newton_uniform");
            ADVECTION2DFEM< D, TYPE, POLICY, SPPOLICY > Nu;
            Nu.first_execute(domain, fem_degree, mesh_h_num, mesh_h_den);
            vcp::matrix< TYPE, POLICY > uu;
            uu.zeros(Nu.reduced_size(), 1);
            for (int i = 0; i < uu.rowsize(); i++) uu(i, 0) = initial_value;
            Nu.setting_newton_tol(512);
            uu = Nu.solve_nls(uu);
            const int uniform_iterations = Nu.newton_iterations();
            progress::end("newton_uniform");
            if (Nu.is_convergence()) {
                // 2. its solution, moved to the graded mesh, is the new start
                progress::begin("newton_transfer");
                const vcp::matrix< TYPE, POLICY > start =
                    transferred_start(experiment_domain::dim<D>(), N, Nu, uu, fem_degree);
                progress::end("newton_transfer");
                std::cout << "newton start         : interpolated from the uniform mesh (constant "
                          << initial_value << " diverged; uniform Newton converged in "
                          << uniform_iterations << " iterations)" << std::endl;
                vcp::time.tic();
                uh = N.solve_nls(start);
                vcp::time.toc();
            } else {
                // 3. the uniform mesh of the same h diverged too: the uniform mesh
                //    of 2h (ONCE; 2 h_num / h_den in lowest terms), constant start
                int cg_a = 2 * mesh_h_num, cg_b = mesh_h_den;
                while (cg_b != 0) { const int cg_t = cg_a % cg_b; cg_a = cg_b; cg_b = cg_t; }
                const int coarse_h_num = 2 * mesh_h_num / cg_a;
                const int coarse_h_den = mesh_h_den / cg_a;
                progress::begin("newton_uniform_coarse");
                ADVECTION2DFEM< D, TYPE, POLICY, SPPOLICY > Nc;
                Nc.first_execute(domain, fem_degree, coarse_h_num, coarse_h_den);
                vcp::matrix< TYPE, POLICY > uc;
                uc.zeros(Nc.reduced_size(), 1);
                for (int i = 0; i < uc.rowsize(); i++) uc(i, 0) = initial_value;
                Nc.setting_newton_tol(512);
                uc = Nc.solve_nls(uc);
                const int coarse_iterations = Nc.newton_iterations();
                progress::end("newton_uniform_coarse");
                if (!Nc.is_convergence()) {
                    std::cout << "newton start         : interpolation impossible"
                                 " (uniform mesh did not converge)" << std::endl;
                } else {
                    // 4. its solution, moved DIRECTLY to the graded mesh (the same
                    //    control-point transfer), is the new start
                    progress::begin("newton_transfer");
                    const vcp::matrix< TYPE, POLICY > start =
                        transferred_start(experiment_domain::dim<D>(), N, Nc, uc, fem_degree);
                    progress::end("newton_transfer");
                    std::cout << "newton start         : interpolated from the uniform mesh h = "
                              << coarse_h_num << "/" << coarse_h_den << " (constant "
                              << initial_value << " diverged on the refined and the uniform h = "
                              << mesh_h_num << "/" << mesh_h_den
                              << " meshes; uniform Newton converged in "
                              << coarse_iterations << " iterations)" << std::endl;
                    vcp::time.tic();
                    uh = N.solve_nls(start);
                    vcp::time.toc();
                }
            }
        }
    }

    vcp::matrix< TYPE, POLICY > uh_full = N.Dirichlet->expand(uh);
    std::cout << "Convergence          : " << (N.is_convergence() ? "true" : "false") << std::endl;
    std::cout << "max | uh |           : " << max(abs(uh_full))(0) << std::endl;
    // ---- ( F'[u^] u^, u^ ): F'[u^] is not coercive if its upper bound is < 0
    // (see "NON-COERCIVITY OF THE LINEARIZATION"; only for a converged u^)
    if (N.is_convergence()) {
        const advection_schur_norm::noncoercivity_bounds nc =
            advection_schur_norm::enclose_linearization_form(*N.Th_rat, uh_full, fem_degree, prob);
        const double q_up   = nc.q.upper();
        const double h10_lo = nc.h10sq.lower();
        std::cout << "(F'u^,u^) upper     : " << q_up << std::endl;
        std::cout << "|u^|_H10^2 lower    : " << h10_lo << std::endl;
        std::cout << "(F'u^,u^)/|u^|^2 up : ";
        if (q_up < 0 && h10_lo > 0)
            std::cout << (advection_schur_norm::ITYPE(q_up)
                          / advection_schur_norm::ITYPE(h10_lo)).upper();
        else
            std::cout << "not negative";
        std::cout << std::endl;
    }
    progress::end("newton");

    {
        vcp::bfem::graphics_output< D, TYPE, POLICY > g = graphics_div_given
            ? vcp::bfem::output_uh_for_graphics(*N.Vh, N.current_function(), graphics_div)
            : vcp::bfem::output_uh_for_graphics(*N.Vh, N.current_function());
        std::ofstream fp("advection_2dfem_points.dat");
        fp.precision(17);
        fp << g.points;
        std::ofstream fc("advection_2dfem_cells.dat");
        fc << g.cells;
        if (graphics_div_given)
            std::cout << "graphics div         : " << graphics_div << std::endl;
        std::cout << "Graphics             : " << g.num_points()
                  << " points / " << g.num_cells()
                  << " cells -> advection_2dfem_points.dat, advection_2dfem_cells.dat"
                  << std::endl;
    }

    // ---- verified bounds --------------------------------------------------
    if (verified_stage) {
        std::cout << std::endl;
        std::cout << "--- verified || I_{V_perp} - S || (non-self-adjoint) ---" << std::endl;
        if (!N.is_convergence()) {
            std::cout << "Newton did not converge; u^ is not a usable approximate solution."
                      << std::endl;
        } else {
            vcp::time.tic();
            try {
                advection_schur_norm::schur_norm_bounds r =
                    advection_schur_norm::verify_I_minus_S_bounds(
                        *N.Th_rat, uh_full, fem_degree, with_first_term,
                        with_ch_comparison, with_lower_bound,
                        memory_budget_gib * 1024.0 * 1024.0 * 1024.0,
                        time_budget_hours * 3600.0,
                        dc.cs2_num, dc.cs4_num, prob);
                std::cout << "reduced V_N (ni)     : " << r.ni << std::endl;
                std::cout << "RT_" << r.q << " (nr)          : " << r.nr << std::endl;
                std::cout << "broken P_" << r.q << " (nb)     : " << r.nb << std::endl;
                std::cout << "mesh vertex width    : " << r.mesh_vertex_width
                          << (r.mesh_vertex_width == 0 ? "  (geometry exact)"
                                                       : "  (enclosed geometry)")
                          << std::endl;
                std::cout << "b coeff width        : " << r.b_coeff_width
                          << (r.b_coeff_width == 0 ? "  (b exact)"
                                                   : "  (enclosed b)")
                          << std::endl;
                std::cout << "u^ coeff width       : " << r.uh_coeff_width << std::endl;
                std::cout << "saddle solve (est)   : "
                          << r.saddle_seconds_estimate / 3600.0 << " h  (one lss, "
                          << 2 * r.ni << " right hand sides)" << std::endl;
                std::cout << "dense working set    : "
                          << r.dense_bytes_estimate / (1024.0 * 1024.0 * 1024.0)
                          << " GiB" << std::endl;
                std::cout << std::endl;

                std::cout << "[2nd term]  Theta = (I-R_N)A^-1 f' T^-1 R_N A^-1 f'|_Vperp"
                          << std::endl;
                if (!r.second_certified) {
                    std::cout << "  NOT CERTIFIED: " << r.message << std::endl;
                } else {
                    std::cout.precision(17);
                    std::cout << "  upper (matrix+flux) : " << r.second_upper.upper() << std::endl;
                    if (r.has_second_lower)
                        std::cout << "  lower               : " << r.second_lower.lower() << std::endl;
                    std::cout.precision(base_precision);
                    if (r.has_second_lower)
                        std::cout << "  bracket width       : "
                                  << ((r.second_upper - r.second_lower) / r.second_lower).upper() * 100
                                  << " % (display)" << std::endl;
                    if (r.has_rho_cert)
                        std::cout << "  sqrt(rho rho~) <=   : " << r.rho_cert.upper() << std::endl;
                    std::cout << "  lam_max(YAY,Y) sup   : " << r.lam_max_sup.upper() << std::endl;
                    if (r.has_old_pencil)
                        std::cout << "  lambda_min form      : " << r.old_pencil_upper.upper()
                                  << "   [reference: manuscript form]" << std::endl;
                    else
                        std::cout << "  lambda_min form      : no bound (enclosure of the"
                                     " squared pencil straddles 0)   [reference]" << std::endl;
                    std::cout << "  lambda_min(Xdn)      : " << r.psd_margin
                              << " / " << r.psd_margin_tilde << " (tilde)" << std::endl;
                    if (r.has_ch_comparison) {
                        std::cout << "  (A) C_h route       : " << r.second_upper_ch_route.upper()
                                  << "   [reference]" << std::endl;
                        std::cout << "  (B) matrix + C_h    : " << r.second_upper_ch_matrix.upper()
                                  << "   [reference]" << std::endl;
                        std::cout << "  rho_L / rho_D       : " << r.rho_L.upper() << " / " << r.rho_D.upper() << std::endl;
                        std::cout << "  ratio (A)/(upper)   : "
                                  << (r.second_upper_ch_route / r.second_upper).upper()
                                  << " (display)" << std::endl;
                    }
                }

                std::cout << "[1st term]  (I-R_N) A^-1 f'|_Vperp" << std::endl;
                if (!r.first_certified) {
                    std::cout << "  not computed" << std::endl;
                } else {
                    std::cout << "  C_h                 : [" << r.c_h.lower()
                              << ", " << r.c_h.upper() << "]" << std::endl;
                    std::cout << "  C_p (unit square)   : " << r.c_p.upper() << std::endl;
                    std::cout << "  ||b||_inf           : " << r.norm_b.upper() << std::endl;
                    std::cout << "  ||div b||_inf       : " << r.norm_divb.upper() << std::endl;
                    if (r.has_c0h) {
                        std::cout << "  C_0h classes        : " << r.c0h_classes
                                  << " (dictionary " << r.c0h_from_dictionary
                                  << ", cache " << r.c0h_from_cache
                                  << ", computed " << r.c0h_computed << ")" << std::endl;
                        std::cout << "  C_0h (upper)        : " << sqrt(r.c0h_sq).upper() << std::endl;
                        std::cout << "  C_h^2               : [" << r.ch_sq.lower()
                                  << ", " << r.ch_sq.upper() << "]" << std::endl;
                    }
                    std::cout << (r.original_g ? "  ||2 u^||_inf        : " : "  ||g'[u^]||_inf      : ")
                              << r.norm_mult.upper() << std::endl;
                    std::cout << "  C1bar / C2bar       : " << r.c1bar.upper()
                              << " / " << r.c2bar.upper() << std::endl;
                    std::cout << "  C1*bar / Kbar       : " << r.c1sbar.upper()
                              << " / " << r.kbar.upper() << std::endl;
                    std::cout << "  upper = C_h C2bar   : " << r.first_upper.upper() << std::endl;
                }

                std::cout << "[invertibility, coercivity]  (S u,u) >= alpha ||u||^2" << std::endl;
                if (r.first_certified && r.second_certified) {
                    std::cout << "  gamma (one-sided)   : " << r.gamma.upper() << std::endl;
                    std::cout << "  C_h^2 gamma         : "
                              << (advection_schur_norm::ITYPE(r.c_h.upper())
                                  * advection_schur_norm::ITYPE(r.c_h.upper()) * r.gamma).upper()
                              << std::endl;
                    std::cout << "  nu = min(C_h^2 gamma, C_h C2bar) : " << r.nu.upper() << std::endl;
                    std::cout << "  1 - mu (upper)      : " << (advection_schur_norm::ITYPE(1) - r.alpha).upper() << std::endl;
                    std::cout << "  nu + 2nd            : "
                              << (r.nu + r.second_upper).upper() << std::endl;
                    if (r.has_coercive) {
                        std::cout << "  alpha               : " << r.alpha.lower()
                                  << "   (> 0: S bijective by Lax-Milgram)" << std::endl;
                        std::cout << "  ||S^-1|| <=         : " << r.sinv_upper.upper() << std::endl;
                    } else {
                        std::cout << "  alpha               : " << r.alpha.lower()
                                  << "   (not > 0: no claim from this test)" << std::endl;
                    }
                } else {
                    std::cout << "  not computed" << std::endl;
                }

                std::cout << "[existence]  NOLTA 12(1) 2021, Theorem 1 (m = 0): 2 K eta < 1" << std::endl;
                if (r.has_newton) {
                    std::cout.precision(base_precision);
                    std::cout << "  delta (flux)        : " << r.delta.upper() << std::endl;
                    std::cout << "  ||T^-1 g_N||        : " << r.res_N.upper() << std::endl;
                    std::cout << "  ||C T^-1 g_N||      : " << r.res_CN.upper() << std::endl;
                    std::cout << "  ||T^-1||            : " << r.tau_T.upper() << std::endl;
                    std::cout << "  ||T^-1 B||          : " << r.beta_B.upper() << std::endl;
                    std::cout << "  ||C T^-1||          : " << r.beta_C.upper() << std::endl;
                    std::cout << "  ||S^-1||            : " << r.sinv_upper.upper() << std::endl;
                    std::cout << "  ||L^-1||            : " << r.linv.upper() << std::endl;
                    if (r.general_K) {
                        std::cout << "  ||u^||_L4           : " << r.u_l4.upper() << std::endl;
                        std::cout << "  K term 2|c2|Cs4^2Cs2 : " << r.k_c2.upper() << std::endl;
                        std::cout << "  K term 6|c3|u_L4Cs4^3: " << r.k_c3_u.upper() << std::endl;
                        std::cout << "  K term 6|c3|Cs4^4eta : " << r.k_c3_eta.upper() << std::endl;
                        std::cout << "  sum of the K terms  : " << r.lip_N.upper() << std::endl;
                    } else
                    std::cout << "  2 C_s4^2 C_s2       : " << r.lip_N.upper() << std::endl;
                    std::cout.precision(17);
                    std::cout << "  eta                 : " << r.eta.upper() << std::endl;
                    std::cout << "  K (Lipschitz)      : " << (r.linv * r.lip_N).upper() << std::endl;
                    std::cout << "  2 K eta             : " << r.K.upper() << std::endl;
                    std::cout.precision(base_precision);
                    if (r.exists)
                        std::cout << "  2 K eta < 1: a solution exists with ||u* - u^||_H10 <= "
                                  << r.rho.upper()
                                  << ", unique in the closed ball of radius 2 eta" << std::endl;
                    else
                        std::cout << "  2 K eta = " << r.K.upper()
                                  << " >= 1: existence NOT proved" << std::endl;
                } else if (!r.newton_message.empty()) {
                    std::cout << "  not computed: " << r.newton_message << std::endl;
                } else {
                    std::cout << "  not computed" << std::endl;
                }

                std::cout << "[total]     || I_Vperp - S ||" << std::endl;
                if (r.has_total) {
                    std::cout << "  <= 1st + 2nd        : " << r.total_upper.upper()
                              << (r.total_upper.upper() < 1
                                      ? "   (< 1: Neumann series applies)"
                                      : "   (>= 1: Neumann series does NOT apply)")
                              << std::endl;
                    if (r.has_ch_comparison) {
                        std::cout << "  kappa_L             : " << r.kappa_L.upper()
                                  << "   [reference]" << std::endl;
                        std::cout << "  kappa_D^min         : " << r.kappa_D_min.upper()
                                  << "   [reference]" << std::endl;
                        std::cout << "  min of the two      : " << r.total_upper_ch_route.upper()
                                  << "   [reference]" << std::endl;
                    }
                } else {
                    std::cout << "  not available" << std::endl;
                }
            }
            catch (const saddle_record::stop_after_saddle&) {
                return 0;                      // ADV_STOP_AFTER_SADDLE=1 (see the top)
            }
            catch (const vcp::verification_error& e) {
                std::cout << "verification failed (no claim): " << e.what() << std::endl;
            }
            catch (const std::exception& e) {
                std::cout << "aborted: " << e.what() << std::endl;
                exit_code = 1;
            }
            vcp::time.toc();
        }
    }

    return exit_code;
}
