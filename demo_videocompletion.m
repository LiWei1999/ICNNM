function [] = demo_videocompletion()
%EXP3 此处显示有关此函数的摘要
%   此处显示详细说明
close all;
disp('reading images ...');
dpath_train= 'highway_train';
dpath_test= 'highway_test';
ksize = [13 13 13];
m = 50;
n = 50;
l = 31;
D = zeros(m, n, l);
D1= zeros(m, n, l);
for i = 1:31
    ipath_train= [dpath_train '/' num2str(i) '.jpg'];
    ipath_test= [dpath_test '/' num2str(i) '.png'];
    I = imread(ipath_test);
    I = im2double(I);
    I1 = imread(ipath_train);
    I1 = im2double(I1);
    D(:,:,i) = I;
    D1(:,:,i) = I1;
end
missing_frames=15;
mids=randperm(l,missing_frames);
nbmiss = length(mids);
Omega = ones(m,n,l);
Omega(:,:,mids) = 0;
gt = D(:,:,mids); %ground truth
pval = 1;
Y = D.*Omega;

% figure;
% %show ground truth
% for i = 1:nbmiss
%     subplot(,nbmiss2i);
%     imshow(gt(:,:,i));
% end

% run ICNNM
A_ref=cconv3mtx(D1,ksize);
[~,~,K] = svd(A_ref, 'econ');

tic;
X_hat = inexact_alm_icnm_3D(Y, Omega,K,ksize);
X_hat = X_hat(:,:,mids);
toc;
acc=0;
for i = 1:nbmiss
    % acc=psnr(X_hat(:,:,i),gt(:,:,i),pval);
    acc = acc+psnr(X_hat(:,:,i),gt(:,:,i),pval);
    % disp([num2str(i) 'st frame, PSNR = ' num2str(acc)]);
%   subplot(3,nbmiss,2*nbmiss+i);
%   imshow(X_hat(:,:,i));
end
acc =acc/missing_frames;
disp([ 'ICNNM, PSNR = ' num2str(acc)]);



end

