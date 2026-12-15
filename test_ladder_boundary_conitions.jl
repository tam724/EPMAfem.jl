include("ladder_full_impl.jl")
include("scripts/grid_gen.jl")

# # # compute a single solution for visualization (gaussian testcase)

grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.1, max_res=0.1, filepath="/tmp/tmp_msh.msh")
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5), min_res=1, max_res=1, filepath="/tmp/tmp_msh.msh")

model = CartesianDiscreteModel((-1.5, 1.5, -1.5, 1.5), (80, 80))
# model = DiscreteModelFromFile("/tmp/tmp_msh.msh")

hierarchy_variant = :L2_Hdiv_Q
bcs = [Inflow(:left, x -> 0), Inflow(:right, x -> 0), Inflow(:bottom, x -> 0), Inflow(:top, x -> 0)]
spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, 39, 0)

# assemble_transport_matrix_part(hierarchy_variant, 2, spaces, gridap_args)

M = assemble_mass_matrix(spaces, gridap_args)
B = assemble_transport_matrix(hierarchy_variant, spaces, gridap_args)
D = assemble_boundary_matrix(hierarchy_variant, bcs, spaces, gridap_args)
X_tr = B + D

N_t = 299
Δt = 1.0 / N_t
# implicit midpoint
A = (M/Δt + X_tr/2);
C = (M/Δt - X_tr/2);

# implicit euler
# A = (M/Δt + X);
# C = (M/Δt);

dx = gridap_args[2]
gaussian(x; σ=0.1, μ=(z=0.0, x=0.0)) = sqrt(2π)/(2π*σ^2)*exp(-1/(2σ^2)*((x[1]-μ.z)^2 + (x[2]-μ.x)^2))
gaussian(; σ=0.1, μ=(z=0.0, x=0.0)) = x -> gaussian(x; σ=σ, μ=μ)

init_angle = π/4
init_pos = (z=-1/sqrt(2), x=3/2 - 1/sqrt(2))
u = let
    u = zeros(n_variables(spaces))
    # M0 = assemble_mass_matrix_part(spaces[0], gridap_args)
    # u0 = M0 \ assemble_vector(v -> ∫(gaussian * v)dx, spaces[0].V)
    # u[n_variables_range(spaces, 0)] .= u0
    for i in 0:PN(spaces)
        Mi = assemble_mass_matrix_part(spaces[i], gridap_args)

        # init_pos = (z=0.0, x=0.5)
        if i == 0
            vali = CircularHarmonic(0, 0)(VectorValue(cos(init_angle), sin(init_angle)))
            ui = Mi \ assemble_vector(v -> ∫(gaussian(μ=init_pos) * v * vali)dx, spaces[i].V)
        else
            vali0 = CircularHarmonic(i, 0)(VectorValue(cos(init_angle), sin(init_angle)))
            vali1 = CircularHarmonic(i, 1)(VectorValue(cos(init_angle), sin(init_angle)))
            ui = Mi \ assemble_vector(v -> ∫(gaussian(μ=init_pos) * val0(v) * vali0 + gaussian(μ=init_pos) * val1(v) * vali1)dx, spaces[i].V)
        end
        u[n_variables_range(spaces, i)] .= ui
    end
    u
end

rhs_angle = π/4
rhs_pos = (z=-1/sqrt(2), x=3/2 - 1/sqrt(2))
b = let
    b = zeros(n_variables(spaces))
    for i in 0:PN(spaces)
        # Mi = assemble_mass_matrix_part(spaces[i], gridap_args)
        angle = π/4
        if i == 0
            vali = CircularHarmonic(0, 0)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
            bi = assemble_vector(v -> ∫(gaussian(μ=rhs_pos) * v * vali)dx, spaces[i].V)
        else
            vali0 = CircularHarmonic(i, 0)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
            vali1 = CircularHarmonic(i, 1)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
            bi = assemble_vector(v -> ∫(gaussian(μ=rhs_pos) * val0(v) * vali0 + gaussian(μ=rhs_pos) * val1(v) * vali1)dx, spaces[i].V)
        end
        b[n_variables_range(spaces, i)] .= bi
    end
    b
end

solver = MKLPardisoSolver()

# # try solve stationary problem
# X = B + D + 100*R
# set_phase!(solver, 12) # analysis/numerical_factorization
# fix_iparm!(solver, :N)
# sol = zeros(n_variables(v, N, spaces))
# Pardiso.pardiso(solver, sol, X, b)
# set_phase!(solver, 33) # solve/iterative_refinement
# fix_iparm!(solver, :N)
# Pardiso.pardiso(solver, sol, X, b)
# f = interpolable_deg(v, spaces, 0, sol)
# heatmap(-1.5:0.005:1.5, -1.5:0.005:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet)

A = 1.0*M + X_tr

set_iparm!(solver, 1, 1)    # keep your own settings
set_iparm!(solver, 11, 1)   # scaling
set_iparm!(solver, 13, 1)   # weighted matching: moves large entries onto the diagonal
set_iparm!(solver, 8, 20)

set_phase!(solver, 12) # analysis/numerical_factorization
fix_iparm!(solver, :N)
Pardiso.pardiso(solver, u, A, b)

set_phase!(solver, 33) # solve/iterative_refinement
fix_iparm!(solver, :N)
Pardiso.pardiso(solver, u, A, b)
@show norm(A*u - b)/norm(b)

set_phase!(solver, Pardiso.RELEASE_ALL) # release internal memory
Pardiso.pardiso(solver)

f = interpolable_deg(spaces, 0, u)
heatmap(-1.5:0.01:1.5, -1.5:0.01:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet)

# # end solve stationary problem

set_phase!(solver, 12) # analysis/numerical_factorization
fix_iparm!(solver, :N)
Pardiso.pardiso(solver, u, A, C*u)



# u .= b
# b .= 0.0

@gif for i in 1:2*N_t # N_t*2
    @show i
    rhs = C*u + b

    set_phase!(solver, 33) # solve/iterative_refinement
    fix_iparm!(solver, :N)
    Pardiso.pardiso(solver, u, A, rhs)
    @show norm(A*u-rhs)/norm(rhs)
    f = interpolable_deg(spaces, 0, u)
    heatmap(-1.5:0.01:1.5, -1.5:0.01:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet)
end

f = interpolable_deg(spaces, 3, u)
heatmap(-1.5:0.01:1.5, -1.5:0.01:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y))[2], aspect_ratio=:equal, cmap=:jet)

function sample_sol(t = 0.0)
    d = rand(MvNormal([init_pos...], 0.1))
    v = [cos(init_angle), sin(init_angle)]
    # compute distance to first boundary
    δt = abs(1.5 - d[2])/v[2]
    if t > δt
        d = d + δt*v
        # specular
        # v = [v[1], -v[2]]
        # diffuse
        θ = -π/2 + asin(2*rand() - 1)
        v = [cos(θ), sin(θ)]
        t = t - δt
    end
    # δt = abs(1.5 - d[1])/v[1]
    # if t > δt
    #     d = d + δt*v
    #     θ = π +  asin(2*rand() - 1)  
    #     # θ = rand()*π + π/2
    #     v = [cos(θ), sin(θ)]
    #     t = t - δt
    # end
    return d + t*v
end

N_samples = 5000000
z = zeros(N_samples)
x = zeros(N_samples)

for i in 1:N_samples
    pos = sample_sol(2.0)
    z[i] = pos[1]
    x[i] = pos[2]
end


begin
    f = interpolable_deg(spaces, 0, u)
    heatmap(-1.5:0.001:1.5, -1.5:0.001:1.5, (x, y) -> f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet, clims=(-0.5, 2))
    ch = CircularHarmonic(0, 0)
    g0 = gaussian(μ=init_pos)(VectorValue(init_pos.z, init_pos.x))
    contour!(-1.5:0.01:1.5, -1.5:0.01:1.5, (z, x) -> gaussian(μ=init_pos)(VectorValue(z, x))/g0, aspect_ratio=:equal, color=:white, colorbar_entry=false, levels=0.1:0.2:0.9)
    plot!([init_pos.z, init_pos.z + cos(init_angle)], [init_pos.x, init_pos.x + sin(init_angle)], arrow=Plots.arrow(:closed, :head, 0.4, 0.4), color=:white, label=nothing)
    xlims!(-1.5, 1.5)
    ylims!(-1.5, 1.5)
    plot!(size=(300, 400), dpi=1000, fontfamily="Computer Modern")
    savefig("temp_results/pure_transport_L2hdiv_maxwell.png")
end

begin
    heatmap(-1.5:0.1:1.5, -1.5:0.1:1.5, (x, y) -> 0.0, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), aspect_ratio=:equal, cmap=:jet, clims=(-0.5, 2))
    histogram2d!(z, x, normalize=true, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), aspect_ratio=:equal, cmap=:jet)
    contour!(-1.5:0.01:1.5, -1.5:0.01:1.5, (z, x) -> gaussian(μ=init_pos)(VectorValue(z, x))/g0, aspect_ratio=:equal, color=:white, colorbar_entry=false, levels=0.1:0.2:0.9)
    plot!([init_pos.z, init_pos.z + cos(init_angle)], [init_pos.x, init_pos.x + sin(init_angle)], arrow=Plots.arrow(:closed, :head, 0.4, 0.4), color=:white, label=nothing)
    xlims!(-1.5, 1.5)
    ylims!(-1.5, 1.5)
    plot!(size=(300, 400), dpi=1000, fontfamily="Computer Modern")
    savefig("temp_results/pure_transport_mc_maxwell.png")
end


set_phase!(solver, -1) # release internal memory
Pardiso.pardiso(solver, u, A, C*u)

f = interpolable_deg(spaces, 0, u)
# multiply f by sqrt(2π) to get the angular integral
begin
    heatmap(-1.5:0.005:1.5, -1.5:0.005:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet)
    # scatter!([init_pos.z], [init_pos.x], color=:black, label=nothing)
    # plot!([init_pos.z, 0.0, 0.75], [0.75, 1.5, 0.75], color=:black, ls=:dash, label=nothing)
    # title!("Vacuum")
    # plot!(size=(315, 300), dpi=1000, fontfamily="Computer Modern")
    # savefig("results_temp_bcs_ladder/specular.png")
end

# begin
#     heatmap(-1.5:0.005:1.5, -1.5:0.005:1.5, (x, y) -> analytic_solution(VectorValue(x, y), 3.0), aspect_ratio=:equal, cmap=:jet)
#     plot!(size=(315, 300), dpi=1000, fontfamily="Computer Modern")
#     savefig("results_Hdiv_boundary/gaussian_isotropic_reference/t_3.png")
# end

