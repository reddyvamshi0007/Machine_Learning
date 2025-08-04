% classification_code.m
% Heart Attack Prediction - KNN, SVM, Decision Tree

clc; clear; close all;

% Load dataset (Assuming you've loaded it into workspace or read CSV)
filename = 'Heart Attack.csv';  % Ensure the file is in MATLAB path
data = readtable(filename);

% Encode class labels to categorical
data.class = categorical(data.class);

% Separate features and labels
X = table2array(data(:, 1:end-1));
Y = data.class;

% Normalize features using z-score
Xnorm = zscore(X);

% Train-test split (70% train, 30% test)
cv = cvpartition(size(Xnorm, 1), 'HoldOut', 0.3);
Xtrain = Xnorm(training(cv), :);
Ytrain = Y(training(cv), :);
Xtest = Xnorm(test(cv), :);
Ytest = Y(test(cv), :);

% ---------------------
% Feature selection (ANOVA F-test)
% ---------------------
num_features = size(Xtrain, 2);
pval = zeros(1, num_features);

for i = 1:num_features
    pval(i) = anova1(Xtrain(:, i), Ytrain, 'off');
end

% Select top 6 features
[~, idx] = sort(pval);
Xtrain = Xtrain(:, idx(1:6));
Xtest = Xtest(:, idx(1:6));

% ---------------------
% Decision Tree Classifier
% ---------------------
treeModel = fitctree(Xtrain, Ytrain);
Ypred_tree = predict(treeModel, Xtest);
acc_tree = sum(Ypred_tree == Ytest) / length(Ytest) * 100;
fprintf('Decision Tree Accuracy: %.2f%%\n', acc_tree);

% 🌳 Visualize Decision Tree
view(treeModel, 'Mode', 'graph');


% ---------------------
% KNN Classifier
% ---------------------
knnModel = fitcknn(Xtrain, Ytrain, ...
    'NumNeighbors', 3, ...
    'Distance', 'euclidean', ...
    'DistanceWeight', 'inverse');
Ypred_knn = predict(knnModel, Xtest);
acc_knn = sum(Ypred_knn == Ytest) / length(Ytest) * 100;
fprintf('Improved KNN Accuracy: %.2f%%\n', acc_knn);

% ---------------------
% SVM Classifier
% ---------------------
svmModel = fitcsvm(Xtrain, Ytrain, ...
    'KernelFunction', 'rbf', ...
    'KernelScale', 'auto', ...
    'Standardize', true);
Ypred_svm = predict(svmModel, Xtest);
acc_svm = sum(Ypred_svm == Ytest) / length(Ytest) * 100;
fprintf('Improved SVM Accuracy: %.2f%%\n', acc_svm);

% ---------------------
% Accuracy Plot
% ---------------------
accuracies = [acc_tree, acc_knn, acc_svm];
modelNames = {'Decision Tree', 'KNN', 'SVM'};

figure;
bar(accuracies, 0.5);
set(gca, 'XTickLabel', modelNames);
ylabel('Accuracy (%)');
title('Classification Accuracy Comparison');
ylim([0 100]);
grid on;

% ---------------------
% Confusion Matrix Plots
% ---------------------
figure;
confusionchart(Ytest, Ypred_tree);
title('Decision Tree Confusion Matrix');

figure;
confusionchart(Ytest, Ypred_knn);
title('KNN Confusion Matrix');

figure;
confusionchart(Ytest, Ypred_svm);
title('SVM Confusion Matrix');
%% ---------------------
% K-Means Clustering and Visualization
% ---------------------

% Use PCA to reduce dimensionality for visualization
[coeff, score, ~, ~, explained] = pca(X);

% Choose first 2 principal components
X_pca = score(:, 1:2);

% Apply K-means clustering (e.g., 2 clusters: positive vs negative)
num_clusters = 2;
[idx_cluster, C] = kmeans(X_pca, num_clusters);

% Plot the clusters
figure;
gscatter(X_pca(:,1), X_pca(:,2), idx_cluster, 'rb', 'ox');
hold on;
plot(C(:,1), C(:,2), 'kx', 'MarkerSize', 12, 'LineWidth', 2); % Cluster centers
title('K-Means Clustering of Patients');
xlabel(sprintf('PC1 (%.2f%% Variance)', explained(1)));
ylabel(sprintf('PC2 (%.2f%% Variance)', explained(2)));
legend('Cluster 1','Cluster 2','Centroids');
grid on;
