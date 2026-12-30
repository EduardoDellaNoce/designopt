# Product families

[All examples](../README.md) · [Run a script](../README.md#run-a-script)

A product family shares component designs between products.
Start with intervals. Then compare sharing decisions for circles and boxes.

| Script | What it shows |
| --- | --- |
| [product_family_design.py](product_family_design.py) | When three products with good intervals can share a component value, and what sharing costs. |
| [product_family_shared_intervals.py](product_family_shared_intervals.py) | The fewest variants for six intervals, and which subsets can share a value at all. |
| [product_family_component_sharing.py](product_family_component_sharing.py) | Which products with circular solution spaces can share one design, with verified costs. |
| [product_family_box_optimization.py](product_family_box_optimization.py) | Shared designs of two components with box solution spaces, against the analytic minimum cost. |
| [product_family_clique_policies.py](product_family_clique_policies.py) | How many searches each clique policy needs, and whether it reaches the smallest group count. |
| [product_family_restricted_assignments.py](product_family_restricted_assignments.py) | That the pruned assignment search returns exactly the assignments of an exhaustive filter. |
| [product_family_commonality_frontier.py](product_family_commonality_frontier.py) | How level-wise validation grows commonality patterns and skips the supersets of a failed one. |

Compare [searches on ellipses](../research_studies/product_family_ellipses.py)
or explore a [family of drones](../application_examples/uav_product_family.py).
