SetFactory("OpenCASCADE");

// Characteristic length
lc = 0.02;

// ------------------------------------------------------------
// Asymmetric fan junction with a semicircular central chamber
// Source at south; drains at southeast, east, northeast, north.
//
// Design choices:
//   * north width matches south width exactly
//   * northeast branch is constant-width
//   * drain slendernesses are matched: L_i / w_i = LS / wS
//   * central chamber is a right-facing semicircle with a flat back wall
//   * geometry is drawn to avoid self-intersections
// ------------------------------------------------------------

// Source parameters
wS = 0.15;
LS = 0.50;
s_target = LS/wS;

// Drain widths
wSE = 0.12;
wE  = 0.14;
wNE = 0.16;
wN  = wS;   // north matches south exactly

// Drain lengths chosen so that L_i / w_i = LS / wS
LSE = s_target*wSE;
LE  = s_target*wE;
LNE = s_target*wNE;
LN  = s_target*wN;

// Semicircular chamber radius
R = 0.22;

// Useful constants
c45 = 0.7071067811865476;

// --- Source branch (south) ---
Point(1)  = {-0.075000, -0.720000, 0, lc};
Point(2)  = { 0.075000, -0.720000, 0, lc};
Point(3)  = { 0.075000, -0.220000, 0, lc};

// --- Southeast branch attachment and outer contact ---
Point(4)  = { 0.107240, -0.192093, 0, lc};
Point(5)  = { 0.390083, -0.474936, 0, lc};
Point(6)  = { 0.474935, -0.390083, 0, lc};
theta_se = -0.5091713152452746;
Point(7)  = { R * Cos(theta_se), R * Sin(theta_se), 0, lc};

// --- East branch attachment and outer contact ---
theta_e = -0.32381034441187345;
Point(8)  = { R * Cos(theta_e), R * Sin(theta_e), 0, lc};
Point(9)  = { 0.675233, -0.070000, 0, lc};
Point(10) = { 0.675233,  0.070000, 0, lc};
Point(11) = { R * Cos(-theta_e), R * Sin(-theta_e), 0, lc};

// --- Northeast branch attachment and outer contact ---
theta_ne = 0.4132292586997136;
Point(12) = { R * Cos(theta_ne), R * Sin(theta_ne), 0, lc};
Point(13) = { 0.578606,  0.465469, 0, lc};
Point(14) = { 0.465469,  0.578606, 0, lc};
Point(15) = { 0.088345,  0.201482, 0, lc};

// --- North branch ---
Point(16) = { 0.075000,  0.220000, 0, lc};
Point(17) = { 0.075000,  0.720000, 0, lc};
Point(18) = {-0.075000,  0.720000, 0, lc};
Point(19) = {-0.075000,  0.220000, 0, lc};
Point(20) = {-0.075000, -0.220000, 0, lc};

// Circle center for chamber arcs
Point(100) = {0.000000, 0.000000, 0, lc};

// Boundary pieces
Line(1)  = {1,2};    // south contact
Line(2)  = {2,3};
Line(3)  = {3,4};
Line(4)  = {4,5};
Line(5)  = {5,6};    // southeast contact
Line(6)  = {6,7};
Circle(7) = {7,100,8};
Line(8)  = {8,9};
Line(9)  = {9,10};   // east contact
Line(10) = {10,11};
Circle(11) = {11,100,12};
Line(12) = {12,13};
Line(13) = {13,14};  // northeast contact
Line(14) = {14,15};
Line(15) = {15,16};
Line(16) = {16,17};
Line(17) = {17,18};  // north contact
Line(18) = {18,19};
Line(19) = {19,20};  // flat back wall of chamber
Line(20) = {20,1};

Curve Loop(1) = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20};
Plane Surface(1) = {1};

Physical Surface("domain") = {1};
Physical Curve("south")     = {1};
Physical Curve("southeast") = {5};
Physical Curve("east")      = {9};
Physical Curve("northeast") = {13};
Physical Curve("north")     = {17};
Physical Curve("walls")     = {2,3,4,6,7,8,10,11,12,14,15,16,18,19,20};
