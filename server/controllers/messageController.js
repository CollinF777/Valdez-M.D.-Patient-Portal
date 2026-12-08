const Message = require("../models/messageModel");
const User = require("../models/userModel");

// builds a key so 3 -> 7 and 7 -> 3 ends up in the same thread
function conversationKey(a, b) {
    // sorts the two IDs and joins them with a hyphen to create a consistent conversation key
    return [a, b].sort((x, y) => x - y).join("-");
}

function parsePositiveInt(value) {
    const n = parseInt(value, 10);
    return Number.isInteger(n) && n > 0 ? n : null;
}

// patients and doctors can message each other, admins can message anyone
function canMessage(senderRole, recipientRole) {
    if (senderRole === "admin" || recipientRole === "admin") return true;
    return (
        (senderRole === "patient" && recipientRole === "doctor") ||
        (senderRole === "doctor" && recipientRole === "patient")
    )
}

// Create message
module.exports.createMessage = async (req, res) => {
    try {
        const sendId = req.user.id;
        const recipientId = parsePositiveInt(req.body.recipientId);
        const messageText = (req.body.message || "").trim();

        if (!recipientId) {
            return res.status(400).json({ error: "Invalid recipient ID" });
        }

        // Make sure proper fields are provided
        if (!sendId || !recipientId) {
            return res.status(400).json({ error: "Missing required fields" });
        }
        else if (!messageText) {
            return res.status(400).json({ error: "Please enter a message" });
        }

        const recipient = await User.findOne({ id: recipientId });
        if (!recipient) {
            return res.status(404).json({ error: "Recipient not found" });
        }
        if (!canMessage(req.user.role, recipient.role)) {
            return res.status(403).json({ error: "You are not allowed to message this user" });
        }

        // Generate new Id
        const last = await Message.findOne().sort({ id: -1 });
        const newId = last ? last.id + 1 : 1;
        
        const newMessage = new Message({
            id: newId,
            date: new Date(),
            senderId: sendId,
            recipientId,
            conversationKey: conversationKey(sendId, recipientId),
            messageText
        });

        await newMessage.save();
        res.status(201).json({ message: "Message created successfully", messageText: newMessage });
    } catch (err) {
        console.error(err);
        res.status(500).json({ error: "Failed to create message" });
    }
}

// Get messages
module.exports.getMessages = async (req, res) => {
    try {
        const me = req.user.id;

        // all non hidden messages for the current user
        const messages = await Message.find({
            $or: [{ senderId: me }, { recipientId: me }],
            deletedFor: { $ne: me }
        }).sort({ date: -1 });

        const threads = new Map();

        for (const msg of messages) {
            if (threads.has(msg.conversationKey)) continue;

            const otherId = msg.senderId === me ? msg.recipientId : msg.senderId;
            threads.set(msg.conversationKey, {
                conversationKey: msg.conversationKey,
                otherUserId: otherId,
                lastMessage: msg.messageText,
                lastDate: msg.date,
                lastSenderId: msg.senderId
            });
        }

        const result = await Promise.all(
            [...threads.values()].map(async (thread) => {
                const other = await User.findOne({ id: thread.otherUserId });

                const unreadCount = await Message.countDocuments({
                    conversationKey: thread.conversationKey,
                    recipientId: me,
                    readAt: null,
                    deletedFor: { $ne: me }
                });

                return {
                    ...thread,
                    otherUserName: other
                        ? `${other.firstName} ${other.lastName}`
                        : "Unknown user",
                    otherUserRole: other ? other.role: null,
                    unreadCount
                };
            })
        );

        return res.status(200).json(result);
    } catch (err) {
        console.error(err);
        return res.status(500).json({ error: "Failed to return messages"});
    }
};

// open a single message (thread)
module.exports.getThread = async (req, res) => {
    try {
        const me = req.user.id;
        const otherId = parsePositiveInt(req.params.otherUserId);

        if (!otherId) {
            return res.status(400).json({ error: "Invalid user ID" });
        }

        const key = conversationKey(me, otherId);

        const messages = await Message.find({
            conversationKey: key,
            deletedFor: { $ne: me } // dont show deleted messages
        }).sort({ date: 1 });

        return res.status(200).json(messages);
    } catch(err) {
        console.error(err);
        return res.status(500).json({ error: "Failed to retrieve messages" });
    }
}

// returns who the current user is allowed to start a conversation with
module.exports.getContacts = async (req, res) => {
    try {
        const me = req.user.id;
        const users = await User.find({ id: { $ne: me } }, "id firstName lastName role");
        const contacts = users
            .filter((u) => canMessage(req.user.role, u.role))
            .map((u) => ({
                id: u.id,
                name: `${u.firstName || ""} ${u.lastName || ""}`.trim() || u.username || "Unknown user",
                role: u.role
            }));
        return res.status(200).json(contacts);
    } catch (err) {
        console.error(err);
        return res.status(500).json({ error: "Failed to retrieve contacts" });
    }
};

// when a user opens a thread is should be marked as read
module.exports.markThreadRead = async (req, res) => {
    try {
        const me = req.user.id;
        const otherId = parsePositiveInt(req.params.otherUserId);
        if (!otherId) {
            return res.status(400).json({ error: "Invalid user ID" });
        }

        const result = await Message.updateMany(
            {
                conversationKey: conversationKey(me, otherId),
                recipientId: me,
                readAt: null,
            }, 
            { $set: { readAt: new Date() } }
        );

        return res.status(200).json({ updated: result.modifiedCount });
    } catch (err) {
        console.error(err);
        return res.status(500).json({ error: "Failed to mark thread as read" });
    }
}

// soft deletes message so when one deletes the other can still see
module.exports.deleteMessage = async (req, res) => {
    try {
        const me = req.user.id;
        const messageId = parsePositiveInt(req.params.id);

        const msg = await Message.findOne({ id: messageId });
        if (!msg) {
            return res.status(404).json({ error: "Message not found" });
        }

        if (msg.senderId !== me && msg.recipientId !== me) {
            return res.status(403).json({ error: "You are not authorized to delete this message" });
        }

        await Message.updateOne(
            { id: messageId },
            { $addToSet: { deletedFor: me } }
        );

        return res.status(200).json({ message: "Message deleted successfully" });
    } catch (err) {
        console.error(err);
        res.status(500).json({ error: "Failed to delete message" });
    }
};
