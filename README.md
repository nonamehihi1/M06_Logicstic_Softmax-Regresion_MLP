# M06_Logicstic_Softmax-Regresion_MLP
Kiến thức học trong M06 liên quan đến Logistic, sofmax và MLP

I. Từ Linear đến Logistic Regression
Ôn lại về Linear Regression: 
- Chúng ta dùng 1 hàm tuyến tính, về cơ bản là 1 đường thằng y = ax + b. Linear sẽ sử dụng tốt cho bài toán dự đoán giá trị liên tục, vì vậy đối với các bài toán phân loại (ví dụ như linear sẽ sử dụng tốt nếu biết giá trị a và b ==>> y, nhưng không thể đưa con số y đó vào 1 khoảng nào đó như là khoảng (0 - 1)) cần sử dụng các hàm như này sigmoid ... để biến giá trị thành xác suất.
<img width="421" height="57" alt="{C67A7A4D-4933-477A-B585-0E9ED434B4A9}" src="https://github.com/user-attachments/assets/f75b5f5e-706c-4807-8873-409945b7e55c" />

Câu hỏi: Sự khác nhau giữa linear và logistic là gì ? 
- output của linear sẽ là những con số cụ thể, còn của logistic sẽ là xác suất
  
Câu hỏi: Tại sao không sử dụng MSE + sigmoid mà lại sử dụng BCE + sigmoid ?
- Ta có sigmoid: <img width="222" height="81" alt="{49B21B96-224E-4480-B160-AD4C29C0E204}" src="https://github.com/user-attachments/assets/ef458d5f-6d41-4ada-b077-d04d5a97276d" />
- Output model : <img width="112" height="38" alt="{61B8C16C-FCCE-49F6-A42B-9ECE6639260D}" src="https://github.com/user-attachments/assets/a27ff688-010f-4fdc-bf24-770f78cdd8ea" />
- Loss MSE: <img width="230" height="73" alt="{DDDBCEF3-E4DD-4E1B-938E-2C6E0706979B}" src="https://github.com/user-attachments/assets/933f1657-49dd-45d0-98c0-39e46dd34a3a" />
- Điều kiện non convex là tồn tại điểm mà <img width="102" height="64" alt="{9FB6AFC2-5D4A-4919-B69A-189D58028AFA}" src="https://github.com/user-attachments/assets/208fb5cd-0c85-472e-a22e-72c9baa5ea19" />
- Ta đạo hàm bậc 2 thu được: <img width="409" height="68" alt="{51324951-B90C-40F9-BC2F-DB4ADB8EEC1C}" src="https://github.com/user-attachments/assets/1d4f0a34-79fe-46ad-975f-e4209658b494" />
dấu sẽ phụ thuộc vào vế nhân sau do vế trước > 0, lấy ví dụ cụ thể với y = 1 và o(z) = 0 ==><img width="309" height="44" alt="{2AEE374C-4F00-4C20-9212-0123F3E6D6CD}" src="https://github.com/user-attachments/assets/bef74014-4053-4846-a9f2-9e0a2095ad55" />
==> âm ==> Tồn tại điểm làm cho đạo hàm bậc 2 < 0 ==> Non Convex

Quy trình của Logistic: <img width="623" height="270" alt="{0686BD46-90AF-4336-9338-AE15B909F759}" src="https://github.com/user-attachments/assets/cebbba05-fce5-44db-9e3f-96b94a1fd82b" />

II. Softmax Regression
Bài toán Softmax sẽ giống bài toán Logistic chỉ khác thay vì chỉ là bài toán phân loại nhị phân thì Softmax sẽ sử dụng để phân loại nhiều hơn 2 nhãn (ví dụ như chó, mèo, lợn...). Ở bài toán Softmax, chúng ta cần 1 hàm có khả năng:
+ Tính K điểm số tuyến tính riêng biệt
+ Biến đổi K điểm số này thành K xác suất riêng biệt (P(y = k|x))
+ Đảm bảo K xác suất này = 1.

Ví dụ: Cho bài toán (Chó/Mèo/Gà, K =3). Ta có z = [2.0, 1.0, -1.0]
- Lấy hàm mũ: e(chó) = e^2 = 7.39, e(mèo) = 2.72, e(gà) = 0.37
- Chuẩn hóa: P(chó) = 7.39/(Tổng e mũ) = 0.705, tương tự với P(mèo), P(gà)
- Ta thu được y^ = [0.705, 0.26, 0.035]

Gradient descent cho Softmax Regression
- Mục tiêu cuối cùng là tìm ra ma trận trọng số W và vector b sao cho hàm L đạt giá trị nhỏ nhất, để làm được điều này, mô hình cần sử dụng thuật toán và tính đạo hàm L theo W và b, khó khăn ở đây là hàm L không nối trực tiếp với W và b mà thông qua như sau:
+ Ma trận W và b tạo ra z.
+ z đi qua softmax tạo ra xác suất dự đoạn y^.
+ Xác suất y^ dùng để dự đoán hàm L.
Vì vậy ta sử dụng quy tắc chuỗi(Chain Rule), thay vì tính đạo hàm L theo W hay b, thì ta sẽ tìm "đạo hàm trung gian" của L theo z trước, sau đó mới tính đạo hàm z theo W và b.
Cụ thể công thức như sau: <img width="189" height="78" alt="{EE3505F8-1CD4-46DB-9F76-D5174BD29C7A}" src="https://github.com/user-attachments/assets/eee2afb1-aa27-416f-83b2-063d94948c7d" />

Ta chia thành 2 thành phần: 
+ Thành phần 1: đạo hàm L theo y^
+ Thành phần 2: đạo hàm y^ theo z : chia thành 2 trường hợp j = k và j != k
Kết quả thu được: <img width="143" height="70" alt="{8B016EE8-6D7C-41BD-89DA-9A1813CE9AC1}" src="https://github.com/user-attachments/assets/95d4b145-a3b6-4805-b7f8-c4f5227767ae" />

Sau khi tính được đạo hàm L theo z, ta có thể đơn giản tính nốt đạo hàm theo W và b:
+ Tính theo b: <img width="378" height="64" alt="{76DA8720-4FBD-4532-A862-C4FC490EB740}" src="https://github.com/user-attachments/assets/474eded8-d3fe-4c66-b1ed-06e86684f485" />
+ tính theo W: <img width="321" height="67" alt="{844E4BA6-8419-49A4-8932-D96187F68BF1}" src="https://github.com/user-attachments/assets/97e9f6f8-7862-4cf7-acc1-1a32e628fd05" />

Quy trình huấn luyện của Softmax Regression:<img width="825" height="407" alt="{F72CA8DF-9A9A-4602-B052-A9D9F44AA426}" src="https://github.com/user-attachments/assets/3273c5a1-2a1d-4a9b-b795-ed8418e96bf8" />




