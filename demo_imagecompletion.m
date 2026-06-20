function [] = demo_imagecompletion()
%EXP3 此处显示有关此函数的摘要
%   此处显示详细说明
close all;
m = 200;
ksize = [13 13];
k1 = ksize(1);
k2 = ksize(2);
Omega = ones(m,m);
ms = 1:2:199;
Omega(:,ms) = 0;
Omega(ms,:) = 0;
inds = Omega>0.1;
disp(['missing rate = ' num2str(sum(~inds(:))/(m*m))]);

% subplot(1,4,1);
% imshow(Y);
% title('input');
% F=getframe;
% imwrite(F.cdata, 'input.jpg'); 
fileExt = '*.png';
test_file='CNNM-master\Kodak24\';
train_file =  'CNNM-master\set8'; 
testlist=dir(fullfile(test_file,fileExt));
trainlist=dir(fullfile(train_file,fileExt));
%inductive convolution eigenvector matrix
    
    A=zeros(m*m*numel(trainlist),k1*k2);
    %use all images in set8
    for train_id=1:numel(trainlist)
        train_fileName = fullfile(train_file,trainlist(train_id).name); 
        image = imread(train_fileName);
        image = imresize(image,[m m]);
        image = im2double(image);
        temp=cconv2mtx(image,ksize);
        A(m*m*(train_id-1)+1:m*m*train_id,:) = temp;
    end
    temp = A.'*A;
    [~,~,K] = svd(temp, 'econ');

kodak_norm=0;
kodak_acc=0;
for test_id =1:24
    test_fileName=fullfile(test_file,testlist(test_id).name);
    X0 = imread(test_fileName);
    X0 = rgb2gray(X0);
    X0 = imresize(X0,[m m]);
    X0 = im2double(X0);
    pval = max(X0(:));
    Y = X0.*Omega;
    
    %ground truth of K
    % temp=cconv2mtx(X0,ksize);
    % [~,~,K0] = svd(temp, 'econ');
    
    

    % run_ICNNM

    %artificial data to generate K
    average_norm=0;
    average_acc=0;
    for train_id=1:20
        artificial_data = 255*rand([m,m]);
        temp=cconv2mtx(artificial_data,ksize);
        temp = temp.'*temp;
        [~,~,K] = svd(temp, 'econ');
        result=cconv2mtx(X0,ksize)*K;
        for i=1:size(result,2)
            fnorm_temp=norm(result(:,i));
            result(:,i)=result(:,i)/fnorm_temp;
        end
        norm_=norm(result,2);
        average_norm = average_norm +norm_;
        tic;
        X_hat = inexact_alm_icnm_2D(Y, Omega,K,ksize);
        toc;
        acc = psnr(X_hat(~inds),X0(~inds),pval);
        average_acc=average_acc+acc;
    end
    kodak_norm=kodak_norm+average_norm/10;
    kodak_acc=kodak_acc+average_acc/10;
    disp(['PSNR (ICNNM) = ' num2str(average_acc/10)]);
    %show results
    % subplot(1,4,4);
    % imshow(X_hat);
    % title('ICNNM');
    % F=getframe;
    % imwrite(F.cdata, 'icnnm.jpg'); 



    %use all images in set8
    % result=cconv2mtx(X0,ksize)*K;
    % for i=1:size(result,2)
    %     fnorm_temp=norm(result(:,i));
    %     result(:,i)=result(:,i)/fnorm_temp;
    % end
    % norm_=norm(result,2);
    % disp(['correlation norm = ' num2str(norm_)]);
    % kodak_norm=kodak_norm+norm_;
    % tic;
    % 
    % X_hat = inexact_alm_icnm_2D(Y, Omega,K0,ksize);
    % toc;
    % acc = psnr(X_hat(~inds),X0(~inds),pval);
    % kodak_acc=kodak_acc+acc;
    % disp(['PSNR (ICNNM) = ' num2str(acc)]);
    
    
    %single image
    % average_norm=0;
    % average_acc=0;
    % for train_id=1:numel(trainlist)
    %     train_fileName = fullfile(train_file,trainlist(train_id).name); 
    %     image = imread(train_fileName);
    %     image = imresize(image,[m m]);
    %     image = im2double(image);
    %     temp=cconv2mtx(image,ksize);
    %     temp = temp.'*temp;
    %     [~,~,K] = svd(temp, 'econ');
    %     result=cconv2mtx(X0,ksize)*K;
    %     for i=1:size(result,2)
    %         fnorm_temp=norm(result(:,i));
    %         result(:,i)=result(:,i)/fnorm_temp;
    %     end
    %     norm_=norm(result,2);
    %     average_norm = average_norm +norm_;
    %     tic;
    %     X_hat = inexact_alm_icnm_2D(Y, Omega,K,ksize);
    %     toc;
    %     acc = psnr(X_hat(~inds),X0(~inds),pval);
    %     average_acc=average_acc+acc;
    % end
    % kodak_norm=kodak_norm+average_norm/8;
    % kodak_acc=kodak_acc+average_acc/8;
    % disp(['PSNR (ICNNM) = ' num2str(average_acc/8)]);
    %show results
    % subplot(1,4,4);
    % imshow(X_hat);
    % title('ICNNM');
    % F=getframe;
    % imwrite(F.cdata, 'icnnm.jpg'); 
end
disp(['average correlation norm = ' num2str(kodak_norm/24)]);
disp(['PSNR (ICNNM_average) = ' num2str(kodak_acc/24)]);
end