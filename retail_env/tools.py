from __future__ import annotations

import json
import sqlite3
from typing import Any, Callable


def _row_to_dict(cursor: sqlite3.Cursor, row: tuple[Any, ...] | None) -> dict[str, Any] | None:
    if row is None or cursor.description is None:
        return None
    cols = [col[0] for col in cursor.description]
    return dict(zip(cols, row))


def _rows_to_list(cursor: sqlite3.Cursor, rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    if cursor.description is None:
        return []
    cols = [col[0] for col in cursor.description]
    return [dict(zip(cols, r)) for r in rows]


def get_order(conn: sqlite3.Connection, order_id: int) -> str:
    cur = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,))
    order = _row_to_dict(cur, cur.fetchone())
    if not order:
        return json.dumps({"error": f"Order {order_id} not found"})
    items_cur = conn.execute("SELECT * FROM order_items WHERE order_id = ?", (order_id,))
    order["items"] = _rows_to_list(items_cur, items_cur.fetchall())
    return json.dumps(order)


def list_orders_by_customer(conn: sqlite3.Connection, customer_id: int) -> str:
    cur = conn.execute("SELECT * FROM orders WHERE customer_id = ? ORDER BY id", (customer_id,))
    return json.dumps({"orders": _rows_to_list(cur, cur.fetchall())})


def get_product(conn: sqlite3.Connection, product_id: int) -> str:
    cur = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,))
    prod = _row_to_dict(cur, cur.fetchone())
    return json.dumps(prod if prod else {"error": f"Product {product_id} not found"})


def get_customer(conn: sqlite3.Connection, customer_id: int) -> str:
    cur = conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,))
    cust = _row_to_dict(cur, cur.fetchone())
    return json.dumps(cust if cust else {"error": f"Customer {customer_id} not found"})


def update_order_status(conn: sqlite3.Connection, order_id: int, status: str) -> str:
    allowed = {
        "pending", "paid", "packed", "shipped",
        "delivered", "cancelled", "refunded", "partially_refunded"
    }
    if status not in allowed:
        return json.dumps({"error": f"Invalid status '{status}'"})
    cur = conn.execute("UPDATE orders SET status = ? WHERE id = ?", (status, order_id))
    conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"error": f"Order {order_id} not found"})
    return json.dumps({"order_id": order_id, "status": status})


def update_shipping_address(conn: sqlite3.Connection, order_id: int, shipping_address: str) -> str:
    cur = conn.execute(
        "UPDATE orders SET shipping_address = ? WHERE id = ?",
        (shipping_address, order_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"error": f"Order {order_id} not found"})
    return json.dumps({"order_id": order_id, "shipping_address": shipping_address})


def update_order_item_status(conn: sqlite3.Connection, item_id: int, line_status: str) -> str:
    allowed = {"active", "returned", "cancelled", "replaced"}
    if line_status not in allowed:
        return json.dumps({"error": f"Invalid line_status '{line_status}'"})
    cur = conn.execute("UPDATE order_items SET line_status = ? WHERE id = ?", (line_status, item_id))
    conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"error": f"Order item {item_id} not found"})
    return json.dumps({"item_id": item_id, "line_status": line_status})


def adjust_inventory(conn: sqlite3.Connection, product_id: int, delta: int) -> str:
    cur = conn.execute(
        "UPDATE products SET stock_qty = stock_qty + ? WHERE id = ?",
        (delta, product_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"error": f"Product {product_id} not found"})
    updated = json.loads(get_product(conn, product_id))
    return json.dumps({"product_id": product_id, "stock_qty": updated["stock_qty"]})


def create_refund(
    conn: sqlite3.Connection,
    order_id: int,
    amount: float,
    reason: str,
    order_item_id: int | None = None,
    status: str = "processed",
    refunded_to_credit: int = 0,
) -> str:
    if status not in {"approved", "processed", "failed"}:
        return json.dumps({"error": f"Invalid refund status '{status}'"})
    cur = conn.execute(
        """
        INSERT INTO refunds (order_id, order_item_id, amount, reason, status, refunded_to_credit)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (order_id, order_item_id, round(float(amount), 2), reason, status, int(refunded_to_credit)),
    )
    conn.commit()
    return json.dumps({
        "refund_id": cur.lastrowid,
        "order_id": order_id,
        "order_item_id": order_item_id,
        "amount": round(float(amount), 2),
        "reason": reason,
        "status": status,
        "refunded_to_credit": int(refunded_to_credit),
    })


def adjust_customer_credit(conn: sqlite3.Connection, customer_id: int, delta: float) -> str:
    cur = conn.execute(
        "UPDATE customers SET store_credit = ROUND(store_credit + ?, 2) WHERE id = ?",
        (round(float(delta), 2), customer_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"error": f"Customer {customer_id} not found"})
    updated = json.loads(get_customer(conn, customer_id))
    return json.dumps({"customer_id": customer_id, "store_credit": updated["store_credit"]})


def update_customer_tier(conn: sqlite3.Connection, customer_id: int, tier: str) -> str:
    if tier not in {"standard", "vip"}:
        return json.dumps({"error": f"Invalid tier '{tier}'"})
    cur = conn.execute("UPDATE customers SET tier = ? WHERE id = ?", (tier, customer_id))
    conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"error": f"Customer {customer_id} not found"})
    return json.dumps({"customer_id": customer_id, "tier": tier})


def create_restock_request(
    conn: sqlite3.Connection,
    product_id: int,
    requested_qty: int,
    supplier_code: str,
    status: str = "submitted",
    priority: str = "normal",
) -> str:
    if status not in {"open", "submitted", "received"}:
        return json.dumps({"error": f"Invalid restock status '{status}'"})
    if priority not in {"normal", "urgent"}:
        return json.dumps({"error": f"Invalid restock priority '{priority}'"})
    cur = conn.execute(
        """
        INSERT INTO restock_requests (product_id, requested_qty, supplier_code, status, priority)
        VALUES (?, ?, ?, ?, ?)
        """,
        (product_id, int(requested_qty), supplier_code, status, priority),
    )
    conn.commit()
    return json.dumps({
        "restock_request_id": cur.lastrowid,
        "product_id": product_id,
        "requested_qty": int(requested_qty),
        "supplier_code": supplier_code,
        "status": status,
        "priority": priority,
    })


TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "get_order": get_order,
    "list_orders_by_customer": list_orders_by_customer,
    "get_product": get_product,
    "get_customer": get_customer,
    "update_order_status": update_order_status,
    "update_shipping_address": update_shipping_address,
    "update_order_item_status": update_order_item_status,
    "adjust_inventory": adjust_inventory,
    "create_refund": create_refund,
    "adjust_customer_credit": adjust_customer_credit,
    "update_customer_tier": update_customer_tier,
    "create_restock_request": create_restock_request,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_order",
        "description": "Retrieve order details and line items by order ID.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "integer"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "list_orders_by_customer",
        "description": "List all orders belonging to a customer ID.",
        "parameters": {
            "type": "object",
            "properties": {"customer_id": {"type": "integer"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "get_product",
        "description": "Retrieve product details and current inventory stock_qty by product ID.",
        "parameters": {
            "type": "object",
            "properties": {"product_id": {"type": "integer"}},
            "required": ["product_id"],
        },
    },
    {
        "name": "get_customer",
        "description": "Retrieve customer details including tier and store_credit.",
        "parameters": {
            "type": "object",
            "properties": {"customer_id": {"type": "integer"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "update_order_status",
        "description": "Update an order's status (pending, paid, packed, shipped, delivered, cancelled, refunded, partially_refunded).",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer"},
                "status": {"type": "string"},
            },
            "required": ["order_id", "status"],
        },
    },
    {
        "name": "update_shipping_address",
        "description": "Update the shipping address on an order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer"},
                "shipping_address": {"type": "string"},
            },
            "required": ["order_id", "shipping_address"],
        },
    },
    {
        "name": "update_order_item_status",
        "description": "Update an order item's line_status (active, returned, cancelled, replaced).",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {"type": "integer"},
                "line_status": {"type": "string"},
            },
            "required": ["item_id", "line_status"],
        },
    },
    {
        "name": "adjust_inventory",
        "description": "Adjust a product's stock_qty by delta (positive to add/restock, negative to deduct).",
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "integer"},
                "delta": {"type": "integer"},
            },
            "required": ["product_id", "delta"],
        },
    },
    {
        "name": "create_refund",
        "description": "Create a refund record for an order (and optionally an order_item_id). Returns refund_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer"},
                "amount": {"type": "number"},
                "reason": {"type": "string"},
                "order_item_id": {"type": ["integer", "null"]},
                "status": {"type": "string", "enum": ["approved", "processed", "failed"]},
                "refunded_to_credit": {"type": "integer"},
            },
            "required": ["order_id", "amount", "reason"],
        },
    },
    {
        "name": "adjust_customer_credit",
        "description": "Adjust a customer's store_credit balance by delta.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer"},
                "delta": {"type": "number"},
            },
            "required": ["customer_id", "delta"],
        },
    },
    {
        "name": "update_customer_tier",
        "description": "Update a customer's tier ('standard' or 'vip').",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer"},
                "tier": {"type": "string", "enum": ["standard", "vip"]},
            },
            "required": ["customer_id", "tier"],
        },
    },
    {
        "name": "create_restock_request",
        "description": "Create a supplier restock request for a product. Returns restock_request_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "integer"},
                "requested_qty": {"type": "integer"},
                "supplier_code": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "submitted", "received"]},
                "priority": {"type": "string", "enum": ["normal", "urgent"]},
            },
            "required": ["product_id", "requested_qty", "supplier_code"],
        },
    },
]