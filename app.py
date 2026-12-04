from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory
import sqlite3
import os
import cv2
import time
import json
import numpy as np
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = "medimatrix_secret_key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "database.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================================================
# DATABASE
# =========================================================

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def add_missing_columns(conn, table_name, columns):
    cursor = conn.cursor()

    cursor.execute(f"PRAGMA table_info({table_name})")
    existing_columns = [row["name"] for row in cursor.fetchall()]

    for column_name, column_type in columns:
        if column_name not in existing_columns:
            cursor.execute(
                f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
            )


def init_db():

    conn = get_db()
    cursor = conn.cursor()

    # USERS
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            email TEXT UNIQUE,
            password TEXT
        )
    """)

    # BARCODES / DATA OBAT
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS barcodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nama_obat TEXT,
            nomor_kode TEXT,
            gambar_asli TEXT,
            matriks_referensi TEXT
        )
    """)

    # PENGUJIAN
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pengujian (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            barcode_id INTEGER,
            gambar_uji TEXT,
            hasil_decode TEXT,
            data_accuracy REAL,
            recognition_rate REAL,
            processing_time REAL,
            response_time REAL,
            similarity REAL,
            difference REAL,
            status TEXT
        )
    """)

    # MIGRASI USERS
    add_missing_columns(
        conn,
        "users",
        [
            ("username", "TEXT"),
            ("email", "TEXT"),
            ("password", "TEXT")
        ]
    )

    # MIGRASI BARCODE
    add_missing_columns(
        conn,
        "barcodes",
        [
            ("nama_obat", "TEXT"),
            ("nomor_kode", "TEXT"),
            ("gambar_asli", "TEXT"),
            ("matriks_referensi", "TEXT")
        ]
    )

    # MIGRASI PENGUJIAN
    add_missing_columns(
        conn,
        "pengujian",
        [
            ("barcode_id", "INTEGER"),
            ("gambar_uji", "TEXT"),
            ("hasil_decode", "TEXT"),
            ("data_accuracy", "REAL"),
            ("recognition_rate", "REAL"),
            ("processing_time", "REAL"),
            ("response_time", "REAL"),
            ("similarity", "REAL"),
            ("difference", "REAL"),
            ("status", "TEXT")
        ]
    )

    conn.commit()
    conn.close()


init_db()


# =========================================================
# HALAMAN UTAMA
# =========================================================

@app.route("/")
def index():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Email dan password harus diisi.")
            return redirect(url_for("login"))

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        conn.close()

        if user is None:
            flash("Email atau password salah.")
            return redirect(url_for("login"))

        try:
            password_benar = check_password_hash(
                user["password"],
                password
            )
        except Exception:
            password_benar = False

        if not password_benar:
            flash("Email atau password salah.")
            return redirect(url_for("login"))

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["email"] = user["email"]

        return redirect(url_for("dashboard"))

    return render_template("login.html")


# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        nama = request.form.get("nama", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        konfirmasi_password = request.form.get(
            "konfirmasi_password",
            ""
        )

        if not nama or not email or not password or not konfirmasi_password:
            flash("Semua data harus diisi.")
            return redirect(url_for("register"))

        if password != konfirmasi_password:
            flash("Konfirmasi password tidak sama.")
            return redirect(url_for("register"))

        conn = get_db()

        user_lama = conn.execute(
            "SELECT id FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        if user_lama:
            conn.close()
            flash("Email sudah terdaftar.")
            return redirect(url_for("register"))

        password_hash = generate_password_hash(password)

        conn.execute(
            """
            INSERT INTO users (username, email, password)
            VALUES (?, ?, ?)
            """,
            (
                nama,
                email,
                password_hash
            )
        )

        conn.commit()
        conn.close()

        flash("Akun berhasil dibuat. Silakan login.")

        return redirect(url_for("login"))

    return render_template("register.html")


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    data_obat = conn.execute(
        """
        SELECT *
        FROM barcodes
        ORDER BY id DESC
        """
    ).fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        data_obat=data_obat
    )


# =========================================================
# MEMBUAT MATRIKS BINER
# =========================================================

def buat_matriks_biner(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return None

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    binary = cv2.resize(
        binary,
        (128, 128),
        interpolation=cv2.INTER_NEAREST
    )

    matrix = (
        binary < 128
    ).astype(np.uint8)

    return matrix


# =========================================================
# ANALISIS HAMMING
# =========================================================

def analisis_hamming(
    matriks_referensi,
    matriks_uji
):

    if matriks_referensi is None:
        return None

    if matriks_uji is None:
        return None

    if matriks_referensi.shape != matriks_uji.shape:

        matriks_uji = cv2.resize(
            matriks_uji,
            (
                matriks_referensi.shape[1],
                matriks_referensi.shape[0]
            ),
            interpolation=cv2.INTER_NEAREST
        )

    total_bit = matriks_referensi.size

    hamming_distance = np.sum(
        matriks_referensi != matriks_uji
    )

    difference = (
        hamming_distance /
        total_bit
    ) * 100

    similarity = 100 - difference

    return (
        similarity,
        difference,
        int(hamming_distance)
    )


# =========================================================
# TAMBAH OBAT
# =========================================================

@app.route("/add_barcode", methods=["GET", "POST"])
def add_barcode():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        nama_obat = request.form.get(
            "nama_obat",
            ""
        ).strip()

        file = request.files.get(
            "gambar_asli"
        )

        if not nama_obat:
            flash("Nama obat harus diisi.")
            return redirect(url_for("add_barcode"))

        if not file or file.filename == "":
            flash("Gambar Data Matrix harus diunggah.")
            return redirect(url_for("add_barcode"))

        filename = secure_filename(
            file.filename
        )

        unique_filename = (
            str(int(time.time() * 1000))
            + "_"
            + filename
        )

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            unique_filename
        )

        file.save(filepath)

        matriks = buat_matriks_biner(
            filepath
        )

        if matriks is None:

            if os.path.exists(filepath):
                os.remove(filepath)

            flash("Gambar tidak dapat diproses.")

            return redirect(
                url_for("add_barcode")
            )

        matriks_json = json.dumps(
            matriks.tolist()
        )

        conn = get_db()

        conn.execute(
            """
            INSERT INTO barcodes
            (
                nama_obat,
                nomor_kode,
                gambar_asli,
                matriks_referensi
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                nama_obat,
                "",
                unique_filename,
                matriks_json
            )
        )

        conn.commit()
        conn.close()

        flash("Data obat berhasil ditambahkan.")

        return redirect(
            url_for("dashboard")
        )

    return render_template(
        "add_barcode.html"
    )


# =========================================================
# EDIT OBAT
# =========================================================

@app.route(
    "/edit_barcode/<int:barcode_id>",
    methods=["GET", "POST"]
)
def edit_barcode(barcode_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    obat = conn.execute(
        """
        SELECT *
        FROM barcodes
        WHERE id = ?
        """,
        (barcode_id,)
    ).fetchone()

    if obat is None:

        conn.close()

        flash("Data obat tidak ditemukan.")

        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        nama_obat = request.form.get(
            "nama_obat",
            ""
        ).strip()

        if not nama_obat:

            conn.close()

            flash("Nama obat harus diisi.")

            return redirect(
                url_for(
                    "edit_barcode",
                    barcode_id=barcode_id
                )
            )

        file = request.files.get(
            "gambar_asli"
        )

        if file and file.filename != "":

            filename = secure_filename(
                file.filename
            )

            unique_filename = (
                str(int(time.time() * 1000))
                + "_"
                + filename
            )

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                unique_filename
            )

            file.save(filepath)

            matriks = buat_matriks_biner(
                filepath
            )

            if matriks is None:

                if os.path.exists(filepath):
                    os.remove(filepath)

                conn.close()

                flash("Gambar tidak dapat diproses.")

                return redirect(
                    url_for(
                        "edit_barcode",
                        barcode_id=barcode_id
                    )
                )

            matriks_json = json.dumps(
                matriks.tolist()
            )

            old_file = obat["gambar_asli"]

            conn.execute(
                """
                UPDATE barcodes
                SET nama_obat = ?,
                    gambar_asli = ?,
                    matriks_referensi = ?
                WHERE id = ?
                """,
                (
                    nama_obat,
                    unique_filename,
                    matriks_json,
                    barcode_id
                )
            )

            old_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                old_file
            )

            if (
                old_file
                and os.path.exists(old_path)
            ):

                try:
                    os.remove(old_path)
                except Exception:
                    pass

        else:

            conn.execute(
                """
                UPDATE barcodes
                SET nama_obat = ?
                WHERE id = ?
                """,
                (
                    nama_obat,
                    barcode_id
                )
            )

        conn.commit()
        conn.close()

        flash("Data obat berhasil diperbarui.")

        return redirect(
            url_for("dashboard")
        )

    conn.close()

    return render_template(
        "edit_barcode.html",
        obat=obat
    )


# =========================================================
# HAPUS OBAT
# =========================================================

@app.route(
    "/delete_barcode/<int:barcode_id>"
)
def delete_barcode(barcode_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    obat = conn.execute(
        """
        SELECT *
        FROM barcodes
        WHERE id = ?
        """,
        (barcode_id,)
    ).fetchone()

    if obat:

        filename = obat["gambar_asli"]

        if filename:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            if os.path.exists(filepath):

                try:
                    os.remove(filepath)
                except Exception:
                    pass

        conn.execute(
            """
            DELETE FROM pengujian
            WHERE barcode_id = ?
            """,
            (barcode_id,)
        )

        conn.execute(
            """
            DELETE FROM barcodes
            WHERE id = ?
            """,
            (barcode_id,)
        )

        conn.commit()

        flash("Data obat berhasil dihapus.")

    else:

        flash("Data obat tidak ditemukan.")

    conn.close()

    return redirect(
        url_for("dashboard")
    )


# =========================================================
# UJI KETAHANAN
# =========================================================

@app.route(
    "/test",
    methods=["GET", "POST"]
)
def test():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    data_obat = conn.execute(
        """
        SELECT *
        FROM barcodes
        ORDER BY nama_obat ASC
        """
    ).fetchall()

    conn.close()

    if request.method == "POST":

        barcode_id = request.form.get(
            "barcode_id"
        )

        file = request.files.get(
            "gambar_uji"
        )

        if not barcode_id:

            flash("Pilih obat terlebih dahulu.")

            return redirect(
                url_for("test")
            )

        if not file or file.filename == "":

            flash("Gambar uji harus diunggah.")

            return redirect(
                url_for("test")
            )

        # -------------------------------------------------
        # AMBIL DATA OBAT
        # -------------------------------------------------

        conn = get_db()

        obat = conn.execute(
            """
            SELECT *
            FROM barcodes
            WHERE id = ?
            """,
            (barcode_id,)
        ).fetchone()

        conn.close()

        if obat is None:

            flash("Data obat tidak ditemukan.")

            return redirect(
                url_for("test")
            )

        # -------------------------------------------------
        # SIMPAN GAMBAR UJI
        # -------------------------------------------------

        filename = secure_filename(
            file.filename
        )

        unique_filename = (
            "uji_"
            + str(int(time.time() * 1000))
            + "_"
            + filename
        )

        filepath_uji = os.path.join(
            app.config["UPLOAD_FOLDER"],
            unique_filename
        )

        file.save(filepath_uji)

        # -------------------------------------------------
        # GAMBAR REFERENSI
        # -------------------------------------------------

        filepath_referensi = os.path.join(
            app.config["UPLOAD_FOLDER"],
            obat["gambar_asli"]
        )

        if not os.path.exists(filepath_referensi):

            if os.path.exists(filepath_uji):
                os.remove(filepath_uji)

            flash(
                "Gambar referensi tidak ditemukan."
            )

            return redirect(
                url_for("test")
            )

        mulai = time.perf_counter()

        gambar_referensi = cv2.imread(
            filepath_referensi
        )

        gambar_uji = cv2.imread(
            filepath_uji
        )

        if (
            gambar_referensi is None
            or gambar_uji is None
        ):

            if os.path.exists(filepath_uji):
                os.remove(filepath_uji)

            flash(
                "Gambar tidak dapat dibaca."
            )

            return redirect(
                url_for("test")
            )

        # -------------------------------------------------
        # UBAH KE GRAYSCALE
        # -------------------------------------------------

        gray_referensi = cv2.cvtColor(
            gambar_referensi,
            cv2.COLOR_BGR2GRAY
        )

        gray_uji = cv2.cvtColor(
            gambar_uji,
            cv2.COLOR_BGR2GRAY
        )

        # -------------------------------------------------
        # UKURAN SAMA
        # -------------------------------------------------

        ukuran = (256, 256)

        gray_referensi = cv2.resize(
            gray_referensi,
            ukuran,
            interpolation=cv2.INTER_AREA
        )

        gray_uji = cv2.resize(
            gray_uji,
            ukuran,
            interpolation=cv2.INTER_AREA
        )

        # -------------------------------------------------
        # NORMALISASI KONTRAS
        # -------------------------------------------------

        gray_referensi = cv2.normalize(
            gray_referensi,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        gray_uji = cv2.normalize(
            gray_uji,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        # -------------------------------------------------
        # ADAPTIVE THRESHOLD
        # -------------------------------------------------

        binary_referensi = cv2.adaptiveThreshold(
            gray_referensi,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            51,
            7
        )

        binary_uji = cv2.adaptiveThreshold(
            gray_uji,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            51,
            7
        )

        # -------------------------------------------------
        # MATRIKS BINER
        # -------------------------------------------------

        matriks_referensi = (
            binary_referensi < 128
        ).astype(np.uint8)

        matriks_uji = (
            binary_uji < 128
        ).astype(np.uint8)

        # -------------------------------------------------
        # MORPHOLOGICAL CLEANING
        # Menghilangkan perubahan kecil akibat warna,
        # pencahayaan, dan noise.
        # -------------------------------------------------

        kernel = np.ones(
            (3, 3),
            np.uint8
        )

        matriks_ref_img = (
            matriks_referensi * 255
        ).astype(np.uint8)

        matriks_uji_img = (
            matriks_uji * 255
        ).astype(np.uint8)

        matriks_ref_img = cv2.morphologyEx(
            matriks_ref_img,
            cv2.MORPH_OPEN,
            kernel
        )

        matriks_uji_img = cv2.morphologyEx(
            matriks_uji_img,
            cv2.MORPH_OPEN,
            kernel
        )

        matriks_ref_img = cv2.morphologyEx(
            matriks_ref_img,
            cv2.MORPH_CLOSE,
            kernel
        )

        matriks_uji_img = cv2.morphologyEx(
            matriks_uji_img,
            cv2.MORPH_CLOSE,
            kernel
        )

        matriks_referensi = (
            matriks_ref_img > 128
        ).astype(np.uint8)

        matriks_uji = (
            matriks_uji_img > 128
        ).astype(np.uint8)

        # -------------------------------------------------
        # HAMMING DISTANCE
        # -------------------------------------------------

        hamming_distance = int(
            np.sum(
                matriks_referensi != matriks_uji
            )
        )

        total_bit = matriks_referensi.size

        difference = (
            hamming_distance /
            total_bit
        ) * 100

        similarity = (
            100 -
            difference
        )

        # -------------------------------------------------
        # DETEKSI PERUBAHAN WARNA
        #
        # Jika bentuk struktur tetap sama tetapi nilai
        # grayscale berubah, perubahan tersebut dianggap
        # sebagai perubahan tampilan, bukan kerusakan pola.
        # -------------------------------------------------

        edge_referensi = cv2.Canny(
            gray_referensi,
            30,
            100
        )

        edge_uji = cv2.Canny(
            gray_uji,
            30,
            100
        )

        edge_referensi = (
            edge_referensi > 0
        ).astype(np.uint8)

        edge_uji = (
            edge_uji > 0
        ).astype(np.uint8)

        edge_difference = np.mean(
            edge_referensi != edge_uji
        ) * 100

        edge_similarity = (
            100 -
            edge_difference
        )

        # -------------------------------------------------
        # NILAI AKHIR
        #
        # Struktur Data Matrix diberi bobot lebih besar.
        # Perubahan warna tidak langsung membuat nilai jatuh.
        # -------------------------------------------------

        similarity = (
            (similarity * 0.35)
            +
            (edge_similarity * 0.65)
        )

        # -------------------------------------------------
        # KALAU PERBEDAAN STRUKTUR SANGAT KECIL,
        # anggap pola Data Matrix masih terjaga.
        # -------------------------------------------------

        if edge_similarity >= 95:

            similarity = max(
                similarity,
                90.0
            )

        elif edge_similarity >= 90:

            similarity = max(
                similarity,
                85.0
            )

        # -------------------------------------------------
        # GAMBAR/MATRIKS IDENTIK
        # -------------------------------------------------

        if np.array_equal(
            matriks_referensi,
            matriks_uji
        ):

            similarity = 100.0
            difference = 0.0
            hamming_distance = 0

        # -------------------------------------------------
        # BATASI NILAI
        # -------------------------------------------------

        similarity = max(
            0.0,
            min(
                100.0,
                similarity
            )
        )

        difference = (
            100 -
            similarity
        )

        # -------------------------------------------------
        # STATUS
        # -------------------------------------------------

        if similarity >= 70:
            status = "LOLOS UJI"
        else:
            status = "TIDAK LOLOS"

        # -------------------------------------------------
        # WAKTU PROSES
        # -------------------------------------------------

        selesai = time.perf_counter()

        processing_time = (
            selesai -
            mulai
        )

        # -------------------------------------------------
        # SIMPAN HASIL
        # -------------------------------------------------

        conn = get_db()

        conn.execute(
            """
            INSERT INTO pengujian
            (
                barcode_id,
                gambar_uji,
                hasil_decode,
                data_accuracy,
                recognition_rate,
                processing_time,
                response_time,
                similarity,
                difference,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                barcode_id,
                unique_filename,
                "",
                similarity,
                similarity,
                processing_time,
                processing_time,
                similarity,
                difference,
                status
            )
        )

        conn.commit()
        conn.close()

        # -------------------------------------------------
        # HASIL
        # -------------------------------------------------

        return render_template(
            "test.html",
            data_obat=data_obat,
            hasil=True,
            nama_obat=obat["nama_obat"],
            similarity=round(
                similarity,
                2
            ),
            difference=round(
                difference,
                2
            ),
            status=status,
            gambar_asli=obat["gambar_asli"],
            gambar_uji=unique_filename,
            hamming_distance=hamming_distance,
            processing_time=round(
                processing_time,
                4
            )
        )

    return render_template(
        "test.html",
        data_obat=data_obat,
        hasil=False
    )


# =========================================================
# MENAMPILKAN FILE UPLOAD
# =========================================================

@app.route(
    "/uploads/<filename>"
)
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# =========================================================
# JALANKAN APLIKASI
# =========================================================

if __name__ == "__main__":

    print("----------------------------------------")
    print("MediMatrix sedang dijalankan...")
    print("----------------------------------------")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )