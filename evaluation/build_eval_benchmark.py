"""Xây dựng bộ 60 truy vấn kiểm thử chuẩn (ground-truth verified) cho hệ thống RAG Hóa học 6-12.

Bộ kiểm thử gồm 60 truy vấn chia đều vào 5 nhóm (mỗi nhóm 12 câu), phủ toàn bộ các khối lớp 6-12:
  1. ly_thuyet_khai_niem    : Khái niệm, định luật, quy tắc lý thuyết SGK
  2. danh_phap_viet_iupac   : Thuật ngữ Hóa học tiếng Việt truyền thống <-> Danh pháp IUPAC 2018
  3. cong_thuc_phuong_trinh : Truy vấn chứa công thức hóa học, ký hiệu ion, phương trình/chất cụ thể
  4. thi_nghiem_hien_tuong  : Hiện tượng thí nghiệm, thuốc thử nhận biết, phương pháp tách tinh chế
  5. ung_dung_thuc_tien     : Ứng dụng thực tế, sản xuất công nghiệp, hóa học môi trường
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
CHUNKS_PATH = PROJECT_ROOT / "web" / "data" / "processed" / "chunks_structured.jsonl"
BENCHMARK_OUT = EVAL_DIR / "retrieval_benchmark_60.jsonl"


# Mỗi đặc tả gồm:
# - id, category, grade (lớp trọng tâm), query
# - valid_grades: các lớp có bài học trực tiếp trả lời câu hỏi này
# - bai_keywords: ít nhất 1 từ khóa chủ đề bài học phải khớp (hoặc rỗng nếu khớp nội dung chặt)
# - must_all: danh sách nhóm đồng nghĩa (mỗi nhóm là list các chuỗi con; chunk phải chứa ít nhất 1 từ trong MỖI nhóm)
RAW_SPECS: list[dict[str, Any]] = [
    # ==================== NHÓM 1: LÝ THUYẾT & KHÁI NIỆM (12 câu) ====================
    {
        "id": "Q01",
        "category": "ly_thuyet_khai_niem",
        "grade": 6,
        "query": "Sự nóng chảy và sự đông đặc của chất khác nhau như thế nào?",
        "valid_grades": [6],
        "bai_keywords": ["chuyển thể", "tính chất"],
        "must_all": [["nóng chảy"], ["đông đặc"]],
    },
    {
        "id": "Q02",
        "category": "ly_thuyet_khai_niem",
        "grade": 6,
        "query": "Thế nào là dung môi, chất tan và dung dịch đồng nhất?",
        "valid_grades": [6],
        "bai_keywords": ["hỗn hợp", "dung dịch"],
        "must_all": [["dung môi"], ["chất tan"], ["dung dịch"]],
    },
    {
        "id": "Q03",
        "category": "ly_thuyet_khai_niem",
        "grade": 7,
        "query": "Hạt nhân nguyên tử được cấu tạo bởi những loại hạt nào và mang điện tích gì?",
        "valid_grades": [7, 10],
        "bai_keywords": ["nguyên tử"],
        "must_all": [["proton"], ["neutron"]],
    },
    {
        "id": "Q04",
        "category": "ly_thuyet_khai_niem",
        "grade": 7,
        "query": "Quy tắc hóa trị dùng để lập công thức hóa học của hợp chất hai nguyên tố được phát biểu ra sao?",
        "valid_grades": [7],
        "bai_keywords": ["hóa trị", "công thức hóa học"],
        "must_all": [["quy tắc hóa trị", "tích của chỉ số và hóa trị"]],
    },
    {
        "id": "Q05",
        "category": "ly_thuyet_khai_niem",
        "grade": 8,
        "query": "Phát biểu nội dung định luật bảo toàn khối lượng trong phản ứng hóa học",
        "valid_grades": [8],
        "bai_keywords": ["bảo toàn khối lượng"],
        "must_all": [["bảo toàn khối lượng"], ["tổng khối lượng"]],
    },
    {
        "id": "Q06",
        "category": "ly_thuyet_khai_niem",
        "grade": 8,
        "query": "Công thức tính nồng độ phần trăm và nồng độ mol của dung dịch là gì?",
        "valid_grades": [8],
        "bai_keywords": ["nồng độ dung dịch"],
        "must_all": [["nồng độ phần trăm", "nồng độ mol"]],
    },
    {
        "id": "Q07",
        "category": "ly_thuyet_khai_niem",
        "grade": 10,
        "query": "Tại sao các nguyên tử lại có xu hướng nhường, nhận hoặc góp chung electron theo quy tắc octet?",
        "valid_grades": [10],
        "bai_keywords": ["octet"],
        "must_all": [["octet"], ["khí hiếm", "8 electron"]],
    },
    {
        "id": "Q08",
        "category": "ly_thuyet_khai_niem",
        "grade": 10,
        "query": "Orbital nguyên tử AO là gì và hình dạng của orbital s, p khác nhau thế nào?",
        "valid_grades": [10],
        "bai_keywords": ["orbital", "cấu tạo nguyên tử"],
        "must_all": [["orbital"], ["hình cầu", "hình số tám"]],
    },
    {
        "id": "Q09",
        "category": "ly_thuyet_khai_niem",
        "grade": 10,
        "query": "Phản ứng tỏa nhiệt và phản ứng thu nhiệt có dấu của biến thiên enthalpy chuẩn như thế nào?",
        "valid_grades": [10, 11],
        "bai_keywords": ["enthalpy"],
        "must_all": [["enthalpy"], ["tỏa nhiệt", "thu nhiệt"]],
    },
    {
        "id": "Q10",
        "category": "ly_thuyet_khai_niem",
        "grade": 11,
        "query": "Nguyên lí chuyển dịch cân bằng Le Chatelier khi thay đổi nhiệt độ, nồng độ, áp suất",
        "valid_grades": [11],
        "bai_keywords": ["cân bằng"],
        "must_all": [["le chatelier", "chuyển dịch cân bằng"]],
    },
    {
        "id": "Q11",
        "category": "ly_thuyet_khai_niem",
        "grade": 11,
        "query": "Theo thuyết Bronsted - Lowry thì chất như thế nào được gọi là acid và base?",
        "valid_grades": [11],
        "bai_keywords": ["lowry", "điện li", "cân bằng trong dung dịch"],
        "must_all": [["lowry"], ["nhường proton", "cho proton", "h+"]],
    },
    {
        "id": "Q12",
        "category": "ly_thuyet_khai_niem",
        "grade": 12,
        "query": "Phân biệt phản ứng trùng hợp và phản ứng trùng ngưng khi điều chế polymer",
        "valid_grades": [12],
        "bai_keywords": ["polymer"],
        "must_all": [["trùng hợp"], ["trùng ngưng"]],
    },

    # ==================== NHÓM 2: DANH PHÁP TIẾNG VIỆT <-> IUPAC 2018 (12 câu) ====================
    {
        "id": "Q13",
        "category": "danh_phap_viet_iupac",
        "grade": 6,
        "query": "Khí oxi chiếm khoảng bao nhiêu phần trăm thể tích không khí và có tính chất gì?",
        "valid_grades": [6],
        "bai_keywords": ["oxygen", "không khí"],
        "must_all": [["oxygen"], ["21%"]],
    },
    {
        "id": "Q14",
        "category": "danh_phap_viet_iupac",
        "grade": 8,
        "query": "Dung dịch bazơ kiềm làm đổi màu giấy quỳ tím và dung dịch phenolphthalein sang màu gì?",
        "valid_grades": [8],
        "bai_keywords": ["base"],
        "must_all": [["base"], ["phenolphthalein"], ["hồng"]],
    },
    {
        "id": "Q15",
        "category": "danh_phap_viet_iupac",
        "grade": 8,
        "query": "Phân loại các oxit axit, oxit bazơ, oxit lưỡng tính và oxit trung tính",
        "valid_grades": [8],
        "bai_keywords": ["oxide"],
        "must_all": [["oxide acid", "acidic oxide", "oxide base", "oxide lưỡng tính"]],
    },
    {
        "id": "Q16",
        "category": "danh_phap_viet_iupac",
        "grade": 9,
        "query": "Rượu etylic có công thức cấu tạo, độ cồn và phản ứng cháy như thế nào?",
        "valid_grades": [9, 11],
        "bai_keywords": ["ethylic alcohol", "alcohol", "bình rượu"],
        "must_all": [["ethylic alcohol", "ethanol", "c2h5oh"], ["độ cồn"]],
    },
    {
        "id": "Q17",
        "category": "danh_phap_viet_iupac",
        "grade": 9,
        "query": "Tính chất hóa học của axit axetic và phản ứng este hóa với rượu etylic",
        "valid_grades": [9, 11],
        "bai_keywords": ["acetic acid", "carboxylic"],
        "must_all": [["acetic acid", "ch3cooh"], ["ester"]],
    },
    {
        "id": "Q18",
        "category": "danh_phap_viet_iupac",
        "grade": 11,
        "query": "Cấu tạo phân tử khí amoniac và tính bazơ yếu của amoniac trong nước",
        "valid_grades": [11],
        "bai_keywords": ["ammonia", "nitrogen"],
        "must_all": [["ammonia", "nh3"], ["chóp tam giác", "base yếu"]],
    },
    {
        "id": "Q19",
        "category": "danh_phap_viet_iupac",
        "grade": 11,
        "query": "Cách pha loãng axit sunfuric đặc an toàn và tính háo nước của axit sunfuric đặc",
        "valid_grades": [11],
        "bai_keywords": ["sulfuric acid", "acid"],
        "must_all": [["sulfuric acid", "h2so4"], ["pha loãng", "háo nước", "rót từ từ"]],
    },
    {
        "id": "Q20",
        "category": "danh_phap_viet_iupac",
        "grade": 11,
        "query": "Phản ứng thế halogen của ankan và quy tắc cộng Markovnikov vào anken",
        "valid_grades": [9, 11],
        "bai_keywords": ["alkane", "alkene", "hydrocarbon"],
        "must_all": [["markovnikov"]],
    },
    {
        "id": "Q21",
        "category": "danh_phap_viet_iupac",
        "grade": 11,
        "query": "Anđehit và xeton thuộc hợp chất cacbonyl có đặc điểm nhóm chức gì?",
        "valid_grades": [11],
        "bai_keywords": ["carbonyl"],
        "must_all": [["aldehyde"], ["ketone"], ["carbonyl"]],
    },
    {
        "id": "Q22",
        "category": "danh_phap_viet_iupac",
        "grade": 12,
        "query": "Phản ứng thủy phân este trong môi trường kiềm (phản ứng xà phòng hóa) tạo ra sản phẩm gì?",
        "valid_grades": [12],
        "bai_keywords": ["ester"],
        "must_all": [["ester"], ["xà phòng hóa", "xà phòng hoá"]],
    },
    {
        "id": "Q23",
        "category": "danh_phap_viet_iupac",
        "grade": 12,
        "query": "Glucozơ và saccarozơ có công thức phân tử và tính chất hóa học đặc trưng nào?",
        "valid_grades": [9, 12],
        "bai_keywords": ["glucose", "saccharose", "carbohydrate"],
        "must_all": [["glucose", "c6h12o6"], ["saccharose", "c12h22o11"]],
    },
    {
        "id": "Q24",
        "category": "danh_phap_viet_iupac",
        "grade": 12,
        "query": "Vì sao các amino axit có tính chất lưỡng tính và tồn tại ở dạng ion lưỡng cực?",
        "valid_grades": [12],
        "bai_keywords": ["amino acid"],
        "must_all": [["amino acid"], ["ion lưỡng cực", "lưỡng tính"]],
    },

    # ==================== NHÓM 3: CÔNG THỨC HÓA HỌC & PHƯƠNG TRÌNH (12 câu) ====================
    {
        "id": "Q25",
        "category": "cong_thuc_phuong_trinh",
        "grade": 7,
        "query": "Liên kết ion trong phân tử NaCl hoặc MgO được hình thành bằng cách nào?",
        "valid_grades": [7, 10],
        "bai_keywords": ["liên kết"],
        "must_all": [["nacl", "mgo"], ["ion"]],
    },
    {
        "id": "Q26",
        "category": "cong_thuc_phuong_trinh",
        "grade": 8,
        "query": "Dung dịch có pH < 7, pH = 7 và pH > 7 tương ứng với môi trường gì?",
        "valid_grades": [8, 11],
        "bai_keywords": ["ph"],
        "must_all": [["ph < 7", "ph > 7", "ph = 7"]],
    },
    {
        "id": "Q27",
        "category": "cong_thuc_phuong_trinh",
        "grade": 9,
        "query": "Dãy hoạt động hóa học của kim loại K, Na, Mg, Al, Zn, Fe, Cu, Ag có ý nghĩa gì?",
        "valid_grades": [9],
        "bai_keywords": ["dãy hoạt động", "kim loại"],
        "must_all": [["dãy hoạt động"], ["fe", "cu"]],
    },
    {
        "id": "Q28",
        "category": "cong_thuc_phuong_trinh",
        "grade": 9,
        "query": "Khí ethylene CH2=CH2 làm mất màu dung dịch nước bromine Br2 theo phản ứng nào?",
        "valid_grades": [9, 11],
        "bai_keywords": ["alkene", "hydrocarbon không no"],
        "must_all": [["ethylene", "ch2=ch2", "c2h4"], ["bromine", "br2"]],
    },
    {
        "id": "Q29",
        "category": "cong_thuc_phuong_trinh",
        "grade": 10,
        "query": "So sánh tính axit và tính khử trong dãy HF, HCl, HBr, HI của nhóm halogen",
        "valid_grades": [10],
        "bai_keywords": ["halide", "halogen"],
        "must_all": [["hf"], ["hcl"], ["hbr"], ["hi"]],
    },
    {
        "id": "Q30",
        "category": "cong_thuc_phuong_trinh",
        "grade": 10,
        "query": "Nước Javel (NaClO) và clorua vôi được điều chế từ khí Cl2 như thế nào?",
        "valid_grades": [10],
        "bai_keywords": ["halogen"],
        "must_all": [["javel", "naclo"], ["cl2", "chlorine"]],
    },
    {
        "id": "Q31",
        "category": "cong_thuc_phuong_trinh",
        "grade": 11,
        "query": "Vì sao phân tử N2 có liên kết ba bền vững nên trơ về mặt hóa học ở nhiệt độ thường?",
        "valid_grades": [11],
        "bai_keywords": ["nitrogen"],
        "must_all": [["n2", "n≡n", "liên kết ba"], ["trơ", "năng lượng liên kết"]],
    },
    {
        "id": "Q32",
        "category": "cong_thuc_phuong_trinh",
        "grade": 11,
        "query": "Khí SO2 vừa thể hiện tính khử vừa thể hiện tính oxi hóa trong những phản ứng nào?",
        "valid_grades": [11],
        "bai_keywords": ["sulfur"],
        "must_all": [["so2", "sulfur dioxide"], ["tính khử", "tính oxi hóa", "tính oxi hoá"]],
    },
    {
        "id": "Q33",
        "category": "cong_thuc_phuong_trinh",
        "grade": 11,
        "query": "Phenol C6H5OH phản ứng với NaOH và tạo kết tủa trắng với nước Br2 ra sao?",
        "valid_grades": [11],
        "bai_keywords": ["phenol"],
        "must_all": [["phenol", "c6h5oh"], ["2,4,6-tribromophenol", "kết tủa trắng"]],
    },
    {
        "id": "Q34",
        "category": "cong_thuc_phuong_trinh",
        "grade": 12,
        "query": "Aniline C6H5NH2 tác dụng với nước bromine tạo kết tủa màu gì?",
        "valid_grades": [12],
        "bai_keywords": ["amine", "nitrogen"],
        "must_all": [["aniline", "c6h5nh2"], ["2,4,6-tribromoaniline", "kết tủa trắng"]],
    },
    {
        "id": "Q35",
        "category": "cong_thuc_phuong_trinh",
        "grade": 12,
        "query": "Ứng dụng và phản ứng nhiệt phân của baking soda NaHCO3 và soda Na2CO3",
        "valid_grades": [12],
        "bai_keywords": ["nhóm ia"],
        "must_all": [["nahco3"], ["na2co3"]],
    },
    {
        "id": "Q36",
        "category": "cong_thuc_phuong_trinh",
        "grade": 12,
        "query": "Sự hình thành phức chất [Cu(NH3)4]2+ hoặc [Cu(H2O)6]2+ của ion kim loại chuyển tiếp",
        "valid_grades": [12],
        "bai_keywords": ["phức chất"],
        "must_all": [["phức chất"], ["cu(nh3)4", "cu(h2o)6", "aqua"]],
    },

    # ==================== NHÓM 4: THÍ NGHIỆM, HIỆN TƯỢNG & TÁCH CHẤT (12 câu) ====================
    {
        "id": "Q37",
        "category": "thi_nghiem_hien_tuong",
        "grade": 6,
        "query": "Khi nào dùng phương pháp lọc, cô cạn và chiết để tách các chất ra khỏi hỗn hợp?",
        "valid_grades": [6],
        "bai_keywords": ["tách chất"],
        "must_all": [["lọc"], ["cô cạn"], ["chiết"]],
    },
    {
        "id": "Q38",
        "category": "thi_nghiem_hien_tuong",
        "grade": 6,
        "query": "Các quy định an toàn khi làm thí nghiệm với hóa chất trong phòng thực hành KHTN",
        "valid_grades": [6, 8],
        "bai_keywords": ["an toàn", "phòng thực hành", "dụng cụ"],
        "must_all": [["phòng thực hành", "an toàn"], ["hóa chất", "hoá chất", "kính bảo vệ"]],
    },
    {
        "id": "Q39",
        "category": "thi_nghiem_hien_tuong",
        "grade": 8,
        "query": "Những yếu tố nào ảnh hưởng đến tốc độ phản ứng hóa học như nhiệt độ, nồng độ, diện tích bề mặt và chất xúc tác?",
        "valid_grades": [8, 10],
        "bai_keywords": ["tốc độ phản ứng"],
        "must_all": [["tốc độ phản ứng"], ["xúc tác"], ["diện tích bề mặt", "nồng độ"]],
    },
    {
        "id": "Q40",
        "category": "thi_nghiem_hien_tuong",
        "grade": 10,
        "query": "Cách nhận biết các ion halide Cl-, Br-, I- bằng dung dịch bạc nitrat AgNO3",
        "valid_grades": [10],
        "bai_keywords": ["halide", "halogen"],
        "must_all": [["agno3"], ["agcl", "agbr", "agi"]],
    },
    {
        "id": "Q41",
        "category": "thi_nghiem_hien_tuong",
        "grade": 11,
        "query": "Nhận biết ion sulfate SO4 2- bằng thuốc thử BaCl2 hoặc Ba(NO3)2 có hiện tượng gì?",
        "valid_grades": [11],
        "bai_keywords": ["sulfate", "sulfuric"],
        "must_all": [["barium", "baso4", "ba2+"], ["nhận biết", "kết tủa trắng"]],
    },
    {
        "id": "Q42",
        "category": "thi_nghiem_hien_tuong",
        "grade": 11,
        "query": "Nguyên tắc của phương pháp chưng cất dựa trên sự khác nhau về nhiệt độ sôi để tách chất lỏng hữu cơ",
        "valid_grades": [11],
        "bai_keywords": ["tách", "tinh chế", "chưng cất"],
        "must_all": [["chưng cất"], ["nhiệt độ sôi"]],
    },
    {
        "id": "Q43",
        "category": "thi_nghiem_hien_tuong",
        "grade": 11,
        "query": "Phân biệt glycerol (alcohol đa chức) và ethanol bằng Cu(OH)2 ở nhiệt độ thường",
        "valid_grades": [11],
        "bai_keywords": ["alcohol"],
        "must_all": [["glycerol", "đa chức"], ["cu(oh)2"], ["xanh lam"]],
    },
    {
        "id": "Q44",
        "category": "thi_nghiem_hien_tuong",
        "grade": 11,
        "query": "Phản ứng tráng bạc của aldehyde với thuốc thử Tollens và phản ứng tạo kết tủa đỏ gạch với Cu(OH)2/OH-",
        "valid_grades": [11],
        "bai_keywords": ["carbonyl"],
        "must_all": [["tollens"], ["đỏ gạch", "cu2o", "tráng bạc"]],
    },
    {
        "id": "Q45",
        "category": "thi_nghiem_hien_tuong",
        "grade": 12,
        "query": "Hiện tượng khi nhỏ dung dịch iodine I2 vào hồ tinh bột và khi đun nóng rồi để nguội",
        "valid_grades": [9, 12],
        "bai_keywords": ["tinh bột", "carbohydrate"],
        "must_all": [["iodine", "i2"], ["tinh bột"], ["xanh tím"]],
    },
    {
        "id": "Q46",
        "category": "thi_nghiem_hien_tuong",
        "grade": 12,
        "query": "Phản ứng màu biuret dùng để nhận biết peptide và protein có từ mấy liên kết peptide trở lên?",
        "valid_grades": [12],
        "bai_keywords": ["peptide", "protein"],
        "must_all": [["biuret"], ["tím"]],
    },
    {
        "id": "Q47",
        "category": "thi_nghiem_hien_tuong",
        "grade": 12,
        "query": "Màu ngọn lửa đặc trưng khi đốt muối của các kim loại kiềm Li+, Na+, K+ là màu gì?",
        "valid_grades": [12],
        "bai_keywords": ["nhóm ia"],
        "must_all": [["ngọn lửa"], ["vàng"], ["tím"]],
    },
    {
        "id": "Q48",
        "category": "thi_nghiem_hien_tuong",
        "grade": 11,
        "query": "Cách tiến hành chuẩn độ acid - base và xác định điểm tương đương bằng chất chỉ thị",
        "valid_grades": [11],
        "bai_keywords": ["chuẩn độ"],
        "must_all": [["chuẩn độ"], ["burette", "điểm tương đương", "phenolphthalein"]],
    },

    # ==================== NHÓM 5: ỨNG DỤNG THỰC TIỄN, CÔNG NGHIỆP & MÔI TRƯỜNG (12 câu) ====================
    {
        "id": "Q49",
        "category": "ung_dung_thuc_tien",
        "grade": 8,
        "query": "Phân đạm, phân lân, phân kali và phân NPK cung cấp những nguyên tố dinh dưỡng nào cho cây trồng?",
        "valid_grades": [8],
        "bai_keywords": ["phân bón"],
        "must_all": [["phân đạm"], ["phân lân"], ["phân kali"]],
    },
    {
        "id": "Q50",
        "category": "ung_dung_thuc_tien",
        "grade": 9,
        "query": "Hiệu ứng nhà kính, chu trình carbon và nguyên nhân gây ra sự ấm lên toàn cầu",
        "valid_grades": [9],
        "bai_keywords": ["chu trình carbon", "ấm lên toàn cầu"],
        "must_all": [["chu trình carbon", "nhà kính"], ["ấm lên toàn cầu", "co2", "methane"]],
    },
    {
        "id": "Q51",
        "category": "ung_dung_thuc_tien",
        "grade": 11,
        "query": "Hiện tượng phú dưỡng ở ao hồ do dư thừa chất dinh dưỡng nitrogen và phosphorus gây hậu quả gì?",
        "valid_grades": [11],
        "bai_keywords": ["phú dưỡng", "nitrogen"],
        "must_all": [["phú dưỡng"], ["tảo", "nitrogen", "phosphorus"]],
    },
    {
        "id": "Q52",
        "category": "ung_dung_thuc_tien",
        "grade": 11,
        "query": "Nguyên nhân hình thành mưa acid từ khí thải SO2 và NOx và tác hại đối với công trình, cây cối",
        "valid_grades": [11],
        "bai_keywords": ["nitrogen", "sulfur", "mưa acid"],
        "must_all": [["mưa acid"], ["so2", "nox", "no2"]],
    },
    {
        "id": "Q53",
        "category": "ung_dung_thuc_tien",
        "grade": 11,
        "query": "Chỉ số octane của xăng là gì và các nguồn nhiên liệu hóa thạch dầu mỏ, khí thiên nhiên",
        "valid_grades": [9, 11],
        "bai_keywords": ["alkane", "nhiên liệu"],
        "must_all": [["octane", "dầu mỏ", "khí thiên nhiên"]],
    },
    {
        "id": "Q54",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Vì sao không nên dùng xà phòng để giặt rửa trong nước cứng chứa nhiều ion Ca2+ và Mg2+?",
        "valid_grades": [12],
        "bai_keywords": ["xà phòng"],
        "must_all": [["xà phòng"], ["nước cứng"], ["ca2+", "mg2+", "kết tủa"]],
    },
    {
        "id": "Q55",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Phân biệt chất béo bão hòa, chất béo không bão hòa và axit béo omega-3, omega-6",
        "valid_grades": [12],
        "bai_keywords": ["ester", "lipid"],
        "must_all": [["omega-3", "omega-6", "glycerol", "acid béo"]],
    },
    {
        "id": "Q56",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Cao su thiên nhiên, lưu hóa cao su với sulfur và các loại tơ tổng hợp nylon-6,6, nitron",
        "valid_grades": [12],
        "bai_keywords": ["tơ", "cao su", "vật liệu polymer"],
        "must_all": [["cao su"], ["lưu hóa", "lưu hoá", "isoprene"]],
    },
    {
        "id": "Q57",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Nguyên tắc hoạt động của pin điện hóa Galvani Zn-Cu và vai trò của anode, cathode, cầu muối",
        "valid_grades": [12],
        "bai_keywords": ["nguồn điện", "pin điện", "thế điện cực"],
        "must_all": [["galvani"], ["anode"], ["cathode"]],
    },
    {
        "id": "Q58",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Ứng dụng của phương pháp điện phân nóng chảy Al2O3 để sản xuất nhôm và tinh luyện đồng",
        "valid_grades": [12],
        "bai_keywords": ["điện phân", "tách kim loại"],
        "must_all": [["điện phân"], ["al2o3", "cryolite", "nhôm"]],
    },
    {
        "id": "Q59",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Điều kiện xảy ra ăn mòn điện hóa và phương pháp bảo vệ điện hóa gắn tấm kẽm lên vỏ tàu biển bằng thép",
        "valid_grades": [12],
        "bai_keywords": ["ăn mòn", "hợp kim"],
        "must_all": [["ăn mòn điện hóa", "ăn mòn điện hoá"], ["tàu biển", "zn", "kẽm"]],
    },
    {
        "id": "Q60",
        "category": "ung_dung_thuc_tien",
        "grade": 12,
        "query": "Phân biệt nước cứng tạm thời, nước cứng vĩnh cửu và các phương pháp làm mềm nước cứng",
        "valid_grades": [12],
        "bai_keywords": ["nhóm iia", "nước cứng"],
        "must_all": [["nước cứng tạm thời"], ["vĩnh cửu"], ["làm mềm"]],
    },
]


def match_relevant_chunks(spec: dict[str, Any], chunks: list[dict[str, Any]]) -> list[str]:
    rel_ids: list[str] = []
    valid_grades = set(spec["valid_grades"])
    bai_kws = [k.lower() for k in spec["bai_keywords"]]
    must_groups = [[w.lower() for w in grp] for grp in spec["must_all"]]

    for c in chunks:
        if int(c["lop"]) not in valid_grades:
            continue
        header_low = f"{c.get('chuong', '')} {c.get('bai', '')}".lower()
        full_low = f"{header_low}\n{c.get('text', '')}".lower()
        if bai_kws and not any(bk in header_low for bk in bai_kws):
            continue
        ok = True
        for grp in must_groups:
            if not any(w in full_low for w in grp):
                ok = False
                break
        if ok:
            rel_ids.append(c["id"])
    return rel_ids


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS_PATH.open("r", encoding="utf-8") if line.strip()]
    BENCHMARK_OUT.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    empty_specs: list[str] = []

    for spec in RAW_SPECS:
        rel_ids = match_relevant_chunks(spec, chunks)
        if not rel_ids:
            empty_specs.append(spec["id"])
        records.append(
            {
                "id": spec["id"],
                "category": spec["category"],
                "grade": spec["grade"],
                "query": spec["query"],
                "relevant_ids": rel_ids,
                "num_relevant": len(rel_ids),
            }
        )

    with BENCHMARK_OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Total benchmark queries: {len(records)}")
    print(f"Queries with 0 relevant chunks: {len(empty_specs)} {empty_specs}")
    counts = [r["num_relevant"] for r in records]
    print(f"Relevant chunks per query: min={min(counts)}, median={sorted(counts)[len(counts)//2]}, max={max(counts)}, avg={sum(counts)/len(counts):.2f}")
    for r in records:
        if r["num_relevant"] == 0 or r["num_relevant"] > 25:
            print(f"  Check {r['id']} ({r['num_relevant']}): {r['query']}")


if __name__ == "__main__":
    main()
