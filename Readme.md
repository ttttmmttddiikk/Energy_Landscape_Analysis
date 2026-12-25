# install
install from Github : pip install git+https://github.com/ttttmmttddiikk/Energy_Landscape_Analysis.git  

# Update to the convergence criterion (December 26, 2026)
The convergence criterion used in the [original study](https://doi.org/10.1371/journal.pmed.1004884) was updated to use the Frobenius norm for the interaction parameter gradients and root mean square (RMS) normalization:

$$
\sqrt{
\frac{
\left\|
\left(
\frac{\partial}{\partial h_1}\log\mathcal{L}(\boldsymbol{h},\boldsymbol{J}),
\ldots,
\frac{\partial}{\partial h_N}\log\mathcal{L}(\boldsymbol{h},\boldsymbol{J})
\right)
\right\|_2^2
+
\left\|
\left(
\frac{\partial}{\partial J_{ij}}\log\mathcal{L}(\boldsymbol{h},\boldsymbol{J})
\right)
\right\|_F^2
}{N+N^2}
}
$$