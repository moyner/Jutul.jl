abstract type NFVMDiscretization <: KGradDiscretization

end

struct NFVMLinearDiscretization{T} <: NFVMDiscretization
    left::Int
    right::Int
    T_left::T
    T_right::T
    mpfa::Vector{Tuple{Int, T}}
end

function Base.show(io::IO, ft::NFVMLinearDiscretization{T}) where {T}
    l, r = Jutul.cell_pair(ft)
    print(io, "NFVMLinearDiscretization{$T} $(l)→$(r)")
    compact = get(io, :compact, false)
    return if !compact
        avg = (abs(ft.T_left) + abs(ft.T_right)) / 2.0
        print(io, ", T≈$avg ($(length(ft.mpfa)) MPFA points)")
    end
end


struct NFVMNonLinearDiscretization{T} <: NFVMDiscretization
    ft_left::NFVMLinearDiscretization{T}
    ft_right::NFVMLinearDiscretization{T}
    scheme::Symbol
end

function NFVMNonLinearDiscretization(l, r; scheme = :ntpfa)
    @assert scheme in (:ntpfa, :nmpfa)
    return NFVMNonLinearDiscretization(l, r, scheme)
end

Jutul.cell_pair(x::NFVMNonLinearDiscretization) = Jutul.cell_pair(x.ft_left)
Jutul.cell_pair(x::NFVMLinearDiscretization) = (x.left, x.right)

function Jutul.discretization_stencil(d::NFVMNonLinearDiscretization, e)
    l = Jutul.discretization_stencil(d.ft_left, e)
    r = Jutul.discretization_stencil(d.ft_right, e)
    return unique!(vcat(l, r))
end

function Base.show(io::IO, ft::NFVMNonLinearDiscretization{T}) where {T}
    l, r = Jutul.cell_pair(ft)
    print(io, "NFVMNonLinearDiscretization{$T} $(l)→$(r)")
    compact = get(io, :compact, false)
    return if !compact
        L = ft.ft_left
        R = ft.ft_right
        avg = (abs(L.T_left) + abs(L.T_right) + abs(R.T_left) + abs(R.T_right)) / 4.0
        print(io, ", T≈$avg ($(length(L.mpfa)) + $(length(R.mpfa)) MPFA points)")
    end
end

"""
    merge_to_avgmpfa(a, b; weighting = :arithmetic)

Form the arithmetic mean of two linear half-face fluxes. This linear blend
does not guarantee a discrete maximum principle: strong permeability contrasts
can produce pressure overshoots or undershoots even with finite reconstructions.
With `weighting = :transmissibility`, use the opposite half-face diagonal
strength as the weight. This limits amplification across permeability contrasts
while preserving a linear, conservative and linearly exact flux approximation.
The weighted variant also has no discrete maximum-principle guarantee.
"""
function merge_to_avgmpfa(a::NFVMLinearDiscretization{T}, b::NFVMLinearDiscretization{T}; weighting = :arithmetic) where {T}
    if weighting == :arithmetic
        mu_left = mu_right = one(T) / 2
    elseif weighting == :transmissibility
        left_strength = abs(a.T_left)
        right_strength = abs(b.T_right)
        if iszero_flux_weight(left_strength) && iszero_flux_weight(right_strength)
            mu_left = mu_right = one(T) / 2
        elseif left_strength > right_strength
            ratio = right_strength / left_strength
            mu_right = inv(one(ratio) + ratio)
            mu_left = ratio * mu_right
        else
            ratio = left_strength / right_strength
            mu_left = inv(one(ratio) + ratio)
            mu_right = ratio * mu_left
        end
    else
        throw(ArgumentError("Unknown half-face weighting: $weighting"))
    end
    function merge_in!(next, x, weight)
        for el in x.mpfa
            c, v = el
            v *= weight
            if haskey(next, c)
                next[c] += v
            else
                next[c] = v
            end
        end
        return next
    end
    l, r = Jutul.cell_pair(a)
    @assert (l, r) == Jutul.cell_pair(b)
    T_l = mu_left * a.T_left + mu_right * b.T_left
    T_r = mu_left * a.T_right + mu_right * b.T_right
    R = typeof(T_l)
    next = Dict{Int, R}()
    merge_in!(next, a, mu_left)
    merge_in!(next, b, mu_right)
    mpfa = Vector{Tuple{Int, R}}()
    for (c, v) in pairs(next)
        if !iszero(v)
            push!(mpfa, (c, v))
        end
    end
    return NFVMLinearDiscretization(l, r, T_l, T_r, mpfa)
end
