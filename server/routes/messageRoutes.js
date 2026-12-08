const express = require("express");
const { createMessage, getMessages, getContacts, getThread, markThreadRead, deleteMessage } = require("../controllers/messageController");
const tokenValidator = require("../middleware/tokenValidator");

const router = express.Router();

// Create message
router.post("/", tokenValidator, createMessage);
// Get messages
router.get("/", tokenValidator, getMessages);
// Get people the user can message
router.get("/contacts", tokenValidator, getContacts);
// Get thread
router.get("/thread/:otherUserId", tokenValidator, getThread);
// Mark thread as read
router.post("/thread/:otherUserId/read", tokenValidator, markThreadRead);
// Delete message
router.delete("/:id", tokenValidator, deleteMessage);

module.exports = router;