% Classification using perceptron
% Reading apple images
A1=imread('apple_04.jpg');
A2=imread('apple_05.jpg');
A3=imread('apple_06.jpg');
A4=imread('apple_07.jpg');
A5=imread('apple_11.jpg');
A6=imread('apple_12.jpg');
A7=imread('apple_13.jpg');
A8=imread('apple_17.jpg');
A9=imread('apple_19.jpg');
% Reading pears images
P1=imread('pear_01.jpg');
P2=imread('pear_02.jpg');
P3=imread('pear_03.jpg');
P4=imread('pear_09.jpg');
% Calculate for each image, colour and roundness

% For Apples
% 1st apple image(A1)
hsv_value_A1=spalva_color(A1); %color
metric_A1=apvalumas_roundness(A1); %roundness
% 2nd apple image(A2)
hsv_value_A2=spalva_color(A2); %color
metric_A2=apvalumas_roundness(A2); %roundness
% 3rd apple image(A3)
hsv_value_A3=spalva_color(A3); %color
metric_A3=apvalumas_roundness(A3); %roundness
% 4th apple image(A4)
hsv_value_A4=spalva_color(A4); %color
metric_A4=apvalumas_roundness(A4); %roundness
% 5th apple image(A5)hsv_value_A5=spalva_color(A5); %color
metric_A5=apvalumas_roundness(A5); %roundness
% 6th apple image(A6)
hsv_value_A6=spalva_color(A6); %color
metric_A6=apvalumas_roundness(A6); %roundness
% 7th apple image(A7)
hsv_value_A7=spalva_color(A7); %color
metric_A7=apvalumas_roundness(A7); %roundness
% 8th apple image(A8)
hsv_value_A8=spalva_color(A8); %color
metric_A8=apvalumas_roundness(A8); %roundness
% 9th apple image(A9)
hsv_value_A9=spalva_color(A9); %color
metric_A9=apvalumas_roundness(A9); %roundness

%For Pears
%1st pear image(P1)
hsv_value_P1=spalva_color(P1); %color
metric_P1=apvalumas_roundness(P1); %roundness
%2nd pear image(P2)
hsv_value_P2=spalva_color(P2); %color
metric_P2=apvalumas_roundness(P2); %roundness
%3rd pear image(P3)
hsv_value_P3=spalva_color(P3); %color
metric_P3=apvalumas_roundness(P3); %roundness
%2nd pear image(P4)
hsv_value_P4=spalva_color(P4); %color
metric_P4=apvalumas_roundness(P4); %roundness
%selecting features(color, roundness, 3 apples and 2 pears)
%A1,A2,A3,P1,P2
%building matrix 2x5
x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P2];
x2=[metric_A1 metric_A2 metric_A3 metric_P1 metric_P2];
% estimated features are stored in matrix P:
P=[x1;x2];
%Desired output vector
T=[1;1;1;-1;-1]; % <- PREVIOUSLY THERE WAS AN ERROR HERE!
%% train single perceptron with two inputs and one output
% generate random initial values of w1, w2 and b
w1 = randn(1);
w2 = randn(1);
b = randn(1);
% Defining Learning Rate (eta)
eta = 0.1;
% calculate weighted sum with randomly generated parameters
v1 = x1(1)*w1 + x2(1)*w2 + b; 
% calculate current output of the perceptron 
if v1 > 0
	y1 = 1;
else
	y1 = -1;
end
% calculate the error
e1 = T(1) - y1;

v2 = x1(2)*w1 + x2(2)*w2 + b;

% calculate current output of the perceptron 
if v2 > 0
	y2 = 1;
else
	y2 = -1;
end
e2 = T(2) - y2;

% 3rd input (A3)
v3 = x1(3)*w1 + x2(3)*w2 + b;
if v3 > 0
    y3 = 1;
else
    y3 = -1;
end
e3 = T(3) - y3;
% 4th input (P1)
v4 = x1(4)*w1 + x2(4)*w2 + b;
if v4 > 0
    y4 = 1;
else
    y4 = -1;
end
e4 = T(4) - y4;
% 5th input (P2)
v5 = x1(5)*w1 + x2(5)*w2 + b;
if v5 > 0
    y5 = 1;
else
    y5 = -1;
end
e5 = T(5) - y5;
% total error
e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);
% write training algorithm
epoch = 0; % To track the number of training iterations
disp(['Initial weights: w1 = ', num2str(w1), ', w2 = ', num2str(w2), ', b = ', num2str(b)]);
while e ~= 0 % executes while the total error is not 0
    epoch = epoch + 1;
    disp(['--- Epoch ', num2str(epoch), ' ---']);

    for i = 1:5
        
        v_current = x1(i)*w1 + x2(i)*w2 + b;
        
        if v_current > 0
            y_current = 1;
        else
            y_current = -1;
        end
        
        e_current = T(i) - y_current;
        if e_current ~= 0
            w1 = w1 + eta * e_current * x1(i);
            w2 = w2 + eta * e_current * x2(i);
            b  = b  + eta * e_current;
            disp(['Example ', num2str(i), ' Error: ', num2str(e_current)]);
        end
    end
    
    % Testing

    % 1st example
    v1 = x1(1)*w1 + x2(1)*w2 + b;
    y1 = sign(v1); 
    e1 = T(1) - y1;
    
    % 2nd example
    v2 = x1(2)*w1 + x2(2)*w2 + b;
    y2 = sign(v2);
    e2 = T(2) - y2;
    
    % 3rd example
    v3 = x1(3)*w1 + x2(3)*w2 + b;
    y3 = sign(v3);
    e3 = T(3) - y3;
    
    % 4th example
    v4 = x1(4)*w1 + x2(4)*w2 + b;
    y4 = sign(v4);
    e4 = T(4) - y4;
    
    % 5th example
    v5 = x1(5)*w1 + x2(5)*w2 + b;
    y5 = sign(v5);
    e5 = T(5) - y5; 
    
	e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);
    
    disp(['New Weights: w1 = ', num2str(w1), ', w2 = ', num2str(w2), ', b = ', num2str(b)]);
    disp(['Total Error: ', num2str(e)]);
end
   
