data {
  int<lower=1> N;
  vector<lower=0>[N] alpha;
}
parameters {
  simplex[N] theta;
}
model {
  theta ~ dirichlet(alpha);
}  