# retail_env/schema.py
from __future__ import annotations

import random
import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    tier TEXT NOT NULL CHECK (tier IN ('standard', 'vip')),
    store_credit REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL,
    stock_qty INTEGER NOT NULL,
    restock_threshold INTEGER NOT NULL DEFAULT 10,
    is_returnable INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL CHECK (
        status IN (
            'pending', 'paid', 'packed', 'shipped',
            'delivered', 'cancelled', 'refunded', 'partially_refunded'
        )
    ),
    payment_method TEXT NOT NULL,
    total_amount REAL NOT NULL,
    shipping_address TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    line_status TEXT NOT NULL CHECK (
        line_status IN ('active', 'returned', 'cancelled', 'replaced')
    )
);

CREATE TABLE IF NOT EXISTS refunds (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    order_item_id INTEGER REFERENCES order_items(id),
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('approved', 'processed', 'failed')),
    refunded_to_credit INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS restock_requests (
    id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(id),
    requested_qty INTEGER NOT NULL,
    supplier_code TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'submitted', 'received')),
    priority TEXT NOT NULL CHECK (priority IN ('normal', 'urgent'))
);
"""


def create_seed_db(db_path: str | Path, seed: int = 42) -> sqlite3.Connection:
    rng = random.Random(seed)
    path = Path(db_path)
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    conn.executescript(SCHEMA_SQL)

    tiers = ["standard", "standard", "standard", "vip"]
    customers = [
        (
            cid,
            f"Customer {cid}",
            f"customer{cid}@example.com",
            rng.choice(tiers),
            round(rng.choice([0.0, 0.0, 15.0, 25.0, 50.0]), 2),
            f"2026-01-{(cid % 28) + 1:02d}T10:00:00Z",
        )
        for cid in range(1, 81)
    ]
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", customers)

    categories = ["electronics", "home", "apparel", "books", "kitchen"]
    products = []
    for pid in range(1, 61):
        price = round(rng.uniform(12.0, 240.0), 2)
        stock = rng.randint(0, 65)
        products.append(
            (
                pid,
                f"SKU-{1000 + pid}",
                f"{rng.choice(categories).title()} Item {pid}",
                rng.choice(categories),
                price,
                stock,
                10,
                0 if pid % 13 == 0 else 1,
            )
        )
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?)", products)

    order_statuses = ["paid", "packed", "shipped", "delivered", "pending"]
    order_items = []
    item_id = 1
    orders = []
    for oid in range(1, 151):
        cid = rng.randint(1, 80)
        status = rng.choice(order_statuses)
        n_items = rng.randint(1, 3)
        total = 0.0
        for _ in range(n_items):
            pid = rng.randint(1, 60)
            qty = rng.randint(1, 3)
            unit_price = products[pid - 1][4]
            total += qty * unit_price
            order_items.append((item_id, oid, pid, qty, unit_price, "active"))
            item_id += 1
        orders.append(
            (
                oid,
                cid,
                status,
                rng.choice(["card", "store_credit", "paypal"]),
                round(total, 2),
                f"{100 + oid} Peachtree St, Atlanta, GA",
                f"2026-02-{(oid % 28) + 1:02d}T14:30:00Z",
            )
        )
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", order_items)

    refunds = [
        (
            rid,
            rid * 4,
            None,
            round(orders[rid * 4 - 1][4], 2),
            "damaged_on_arrival",
            "processed",
            0,
        )
        for rid in range(1, 26)
    ]
    conn.executemany("INSERT INTO refunds VALUES (?, ?, ?, ?, ?, ?, ?)", refunds)

    restocks = [
        (
            rrid,
            rrid * 2,
            25,
            f"SUP-{(rrid % 8) + 1:02d}",
            rng.choice(["open", "submitted", "received"]),
            "normal",
        )
        for rrid in range(1, 26)
    ]
    conn.executemany("INSERT INTO restock_requests VALUES (?, ?, ?, ?, ?, ?)", restocks)

    conn.commit()
    return conn