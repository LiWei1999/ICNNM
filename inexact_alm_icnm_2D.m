function [X] = inexact_alm_icnm_2D(Y, G, K, ksize, lambda, tol, maxIter)
%%% This matlab code implements the (inexact) augmented Lagrange multiplier method for
%%% min_{x}  |A(X)|_* + 0.5*ksize(1)*ksize(2)*lambda |P_Omega(x - y)|_2^2
%%% A(X) -- linear operator that returns the convolutional matrix of X
%%% | |_* -- the nuclear norm of a matrix
%% parameters:
% Y -- m x n vector of observations (required input),with the missing entries being filled with zero
% G -- m x n vector with 1 and 0 denoting the observed and missing entries respecitvely (required input) 
% ksize -- kernel size (required input) 
% lambda -- weight parameter
%      - DEFAULT 1000
% tol -- tolerance for stopping criterion.
%     -- DEFAULT 1e-7 
% maxIter -- maximum number of iterations
%         -- DEFAULT 1000
%
[m, n] = size(Y);
k1 = ksize(1);
k2 = ksize(2);

if nargin < 7 || isempty(maxIter)
    maxIter = 1000;
end

if nargin < 6 || isempty(tol)
    tol = 1e-7;
end

if nargin < 5 || isempty(lambda)
    lambda = 1000;
end

fnorm = sqrt(k1*k2)*norm(Y,'fro');

% initialize
W = zeros(m*n,k1*k2); %Lagrange multiplier 
X = Y;

%parameters
obsrate = sum(G(:)>0.5)/(m*n);
mu = obsrate/fnorm; % this one can be tuned
rho = 1.05; % this one should be chosen carefully

iter = 0;
%% loop
Z = zeros(m*n,k1*k2);
while iter < maxIter       
   iter = iter + 1;   
    %update x
    temp = adj_2D((mu*Z + W)*K.',[m n],ksize);
    temp = lambda*Y+temp;
    diagA = lambda*G + mu*k1*k2;
    X = temp./diagA;
    %update Z
    Ax = cconv2mtx(X,ksize)*K;
    temp = Ax - W./mu;
    for i =1:size(temp,2)
        fnorm_temp=norm(temp(:,i));
        if fnorm_temp-1/mu>0
            Z(:,i) = temp(:,i)*(fnorm_temp-1/mu)/fnorm_temp;
        end
    end
    
    H = Z-Ax;
    %% stop Criterion    
    stopCriterion = norm(H, 'fro') / fnorm;
    if iter == 1 || mod(iter,100)==0 || stopCriterion < tol
        disp(['Iteration' num2str(iter) ', mu ' num2str(mu) ', stopCriterion ' num2str(stopCriterion)]);
    end
    
    if stopCriterion < tol
        break;
    else
        W = W + mu*H;
        mu = min(mu*rho,10^10);
    end    
end
end

