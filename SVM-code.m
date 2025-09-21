%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
%res = xlsread('datatall.xlsx');
res = xlsread('TH.xlsx');
%%  划分训练集和测试集

testnum = 62;
%temp = randperm(102);
P_train = res(1: testnum, 1: 1)';
T_train = res(1: testnum, 2)';
M = size(P_train, 2);

P_test = res(testnum+1: end, 1: 1)';
T_test = res(testnum+1: end, 2)';
N = size(P_test, 2);

%%  数据归一化
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input );
t_train = T_train;
t_test  = T_test ;

%%  转置以适应模型
p_train = p_train'; p_test = p_test';
t_train = t_train'; t_test = t_test';
%%  留一法
c = 5.0;      % 惩罚因子
g = 0.02;      % 径向基函数参数
indices = crossvalind('Kfold',testnum,testnum);
cmd = ['-t 0','-c', num2str(c),'-g', num2str(g),'-b 1'];
% cmd = ['-t 2', '-c', num2str(c), '-g', num2str(g)];
prob = zeros(testnum,1);
label = zeros(testnum,1);
acc = zeros(testnum,1);
validpos = zeros(testnum,1);
tdata = zeros(testnum,1);
%indices = crossvalind('Kfold', 9, 80);%将数据样本随机分割为3部分
for i = 1:testnum %循环testnum次，分别取出第i部分作为测试样本，其余两部分作为训练样本
    vali = (indices == i);
    trai = ~vali;
    n = find(vali ==1);
    traiData = p_train(trai, :);
    valiData = p_train(vali, :);
    trailabel = t_train(trai,:);
    valilabel = t_train(vali,:);
    validpos(i,1)=valiData;
    model = libsvmtrain(trailabel,traiData,cmd);
    [predict_label, accuracy, dec_values] = libsvmpredict(valilabel, valiData, model);
    label(n,1) =  predict_label;
    acc(n,1) = accuracy(1);
    prob(n,1) = dec_values;
    tdata(n,1) = valiData;
end
%% 绘制ROC曲线
% 生成ROC曲线数据
l = 1;
if dec_values<0 && predict_label == 0
    l = 1;
end
if dec_values>0 && predict_label == 0
    l = 0;
end
if dec_values<0 && predict_label == 1
    l = 0;
end
if dec_values>0 && predict_label == 1
    l = 1;
end
[X_roc, Y_roc, thresholds, AUC] = perfcurve(t_train, prob, l);  % 假设1是正类
distances = sqrt((1 - Y_roc).^2 + X_roc.^2);
[~, idx_dist] = min(distances);
THr = thresholds(idx_dist);
x1 = find(prob == THr);
thres = tdata(x1);
%%
finalmodel = libsvmtrain(t_train,p_train,cmd);
[predict_label1, finalaccuracy1, ~] = libsvmpredict(t_test,p_test, finalmodel);
%[predict_label2, finalaccuracy2, ~] = libsvmpredict(t_train, p_train, finalmodel);
%%
% 初始化画布
figure('Units', 'centimeters', 'Position', [10 10 12 10],... % 设置出版标准尺寸
       'Color', 'white', 'Renderer', 'painters'); % 矢量渲染器
ax = gca; 
hold on;

% 核心绘图
plot(X_roc, Y_roc, 'Color', 'r',... % 定制科技蓝
     'LineWidth', 3.5, 'LineJoin', 'round');
plot([0 1], [0 1], 'Color', [0.5 0.5 0.5],... % 灰色参考线
     'LineStyle', ':', 'LineWidth', 1.5);

% 图表美化
ax.XLim = [0 1]; 
ax.YLim = [0 1];
ax.XLabel.String = 'False Positive Rate';
ax.YLabel.String = 'True Positive Rate';
ax.Title.String = 'Receiver Operating Characteristic';
ax.FontName = 'Arial'; % 期刊标准字体
ax.FontSize = 10;
ax.LabelFontSizeMultiplier = 1.1; 
ax.TitleFontSizeMultiplier = 1.2;
ax.LineWidth = 1.2;
ax.TickDir = 'out'; % 外向刻度线
ax.TickLength = [0.015 0.015];
ax.XGrid = 'on';
ax.YGrid = 'on';
ax.GridLineStyle = '-';
ax.GridAlpha = 0.1; % 半透明网格线
ax.Box = 'on';
ax.Layer = 'top'; % 网格在数据层下方

% 专业级图例（右下角定位）
legend({'Linear SVM', 'Random chance'},...
       'Location', 'southeast',... % 使用预定义右下角位置
       'FontSize', 9,...
       'EdgeColor', [0.4 0.4 0.4],... % 添加浅灰边框
       'Color', [1 1 1 0.9],... % 提高背景不透明度
       'Box', 'on'); 

% 调整统计标注位置避免重叠（原0.6,0.25修改为）
text(0.7, 0.2, sprintf('AUC = %.3f', AUC),... % X从0.6→0.45，Y从0.25→0.18
     'FontSize', 12,...
     'FontWeight', 'bold',...
     'BackgroundColor', [1 1 1 0.7],...
     'EdgeColor', 'w',...
     'Margin', 1); % 增加文本边距

%%  性能评价
error1 = sum((predict_label1' == T_test )) / N * 100;
%error2 = sum((predict_label2' == T_train)) / M * 100;


%%  混淆矩阵
figure
cm = confusionchart(T_test, predict_label1);
cm.Title = 'Confusion Matrix for Test Data';
cm.ColumnSummary = 'column-normalized';
cm.RowSummary = 'row-normalized';

% 
% figure
% cm = confusionchart(T_train, predict_label2);
% cm.Title = 'Confusion Matrix for Train Data';
% cm.ColumnSummary = 'column-normalized';
% cm.RowSummary = 'row-normalized';
% 
% 导出设置
if AUC>0.8 && error1>0.8
exportgraphics(gcf, 'ROC_ScienceStyle.tif',...
               'Resolution', 600,... % 出版级分辨率
               'ContentType', 'vector'); % 保持矢量特性
end

%%
