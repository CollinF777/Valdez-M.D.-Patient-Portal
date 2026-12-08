const mongoose = require("mongoose");
const Schema = mongoose.Schema;
const messageSchema = new Schema ({
    id: { type: Number, unique: true, required: true },
    date: { type: Date, default: Date.now },
    senderId: { type: Number, required: true },
    recipientId: { type: Number, required: true },
    // key for the convo stores as "smallerId-largerId" so patient 3 to doctor 7 is one thread no matter what, would just be 3-7
    // index true lets us search for it quicker
    conversationKey: { type: String, required: true, index: true },
    messageText: String,
    readAt: { type: Date, default: null },
    // soft delete so it doesnt delete for both now
    deletedFor: { type: [Number], default: [] }
});
module.exports = mongoose.model("Message", messageSchema);