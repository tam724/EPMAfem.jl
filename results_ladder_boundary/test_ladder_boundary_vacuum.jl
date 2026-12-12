include(joinpath(@__DIR__, "../ladder_full_impl.jl"))
include(joinpath(@__DIR__, "../scripts/grid_gen.jl"))

# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.8, max_res=0.08, filepath=joinpath(@__DIR__, "msh_0.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.4, max_res=0.04, filepath=joinpath(@__DIR__, "msh_1.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.2, max_res=0.02, filepath=joinpath(@__DIR__, "msh_2.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.1, max_res=0.01, filepath=joinpath(@__DIR__, "msh_3.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.05, max_res=0.005, filepath=joinpath(@__DIR__, "msh_4.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5), min_res=1, max_res=1, filepath="/tmp/tmp_msh.msh")

# model = CartesianDiscreteModel((-1.5, 1.5, -1.5, 1.5), (80, 80); isperiodic=(true, true))

results = Dict()
bcs = [Inflow(:left, x -> 0.0), Inflow(:right, x -> 0.0), Inflow(:bottom, x -> 0.0), Inflow(:top, x -> 0.0)]
rhs_angle = π/4
rhs_pos = (z=-1/sqrt(2), x=3/2 - 1/sqrt(2))
for hierarchy_variant in [:H1_L2, :L2_H1, :L2_Hdiv_H1_H1]
    for N in [11, 21, 31, 41, 51]
        for msh_id in [0, 1, 2, 3, 4]
            for N_t in [299, 499]
                @show (hierarchy_variant, N, msh_id, N_t)
                model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(msh_id).msh"))
                spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, N, 0)

                M = assemble_mass_matrix(spaces, gridap_args)
                B = assemble_transport_matrix(hierarchy_variant, spaces, gridap_args)
                D = assemble_boundary_matrix(hierarchy_variant, bcs, spaces, gridap_args)
                X_tr = B + D

                dx = gridap_args[2]
                gaussian(x; σ=0.1, μ=(z=0.0, x=0.0)) = sqrt(2π)/(2π*σ^2)*exp(-1/(2σ^2)*((x[1]-μ.z)^2 + (x[2]-μ.x)^2))
                gaussian(; σ=0.1, μ=(z=0.0, x=0.0)) = x -> gaussian(x; σ=σ, μ=μ)

                u = zeros(n_variables(spaces))
                b = let
                    b = zeros(n_variables(spaces))
                    for i in 0:PN(spaces)
                        # Mi = assemble_mass_matrix_part(spaces[i], gridap_args)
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

                Δt = 1.0 / N_t
                # implicit midpoint
                A = (M/Δt + X_tr/2);
                C = (M/Δt - X_tr/2);

                solver = MKLPardisoSolver()

                set_phase!(solver, Pardiso.ANALYSIS_NUM_FACT)
                fix_iparm!(solver, :N)
                Pardiso.pardiso(solver, u, A, u)

                for i in 1:2*N_t # N_t*2
                    rhs = C*u + b

                    set_phase!(solver, Pardiso.SOLVE_ITERATIVE_REFINE)
                    fix_iparm!(solver, :N)
                    Pardiso.pardiso(solver, u, A, rhs)
                end
                    
                set_phase!(solver, Pardiso.RELEASE_ALL)
                Pardiso.pardiso(solver)

                results[(hierarchy_variant, N, msh_id, N_t)] = copy(u)
                serialize(joinpath(@__DIR__, "results.jls"), results)
            end
        end
    end
end

function ray_int(pos, init_pos, init_angle; σ=0.1, A = 1/(2π*σ^2))
    ωz, ωx = cos(init_angle), sin(init_angle)
    dz, dx = pos.z - init_pos.z, pos.x - init_pos.x
    a = dz*ωz + dx*ωx              # distance along the ray
    h = dz*ωx - dx*ωz              # perpendicular distance
    A * σ * sqrt(π/2) * exp(-h^2/(2σ^2)) * (1 + erf(a/(sqrt(2)*σ)))
end

results = deserialize(joinpath(@__DIR__, "results.jls"))
hierarchy_variant = :H1_L2
NN = 41
for msh_id in [0, 1, 2, 3, 4]
    u = results[(hierarchy_variant, NN, msh_id, 299)]
    model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(msh_id).msh"))
    spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)

    f = interpolable_deg(spaces, 0, u).interp.uh
    dx = gridap_args[2]
    f_exact(x) = ray_int((z=x[1], x=x[2]), rhs_pos, rhs_angle)
    L2_error = sqrt(sum(∫((f_exact - f)*(f_exact - f))dx))
    rel_L2_error = L2_error / sqrt(sum(∫(x -> f_exact(x)*f_exact(x))dx))
    @show L2_error, rel_L2_error
end

msh_id = 4
u = results[(hierarchy_variant, NN, msh_id, 299)]
model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(msh_id).msh"))
spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)
f = interpolable_deg(spaces, 0, u)
heatmap(-1.5:0.01:1.5, -1.5:0.01:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y)), aspect_ratio=:equal, cmap=:jet)

heatmap(-1.5:0.01:1.5, -1.5:0.01:1.5, (x, y) -> sqrt(2π)*ray_int((z=x, x=y), rhs_pos, rhs_angle), aspect_ratio=:equal, cmap=:jet)


