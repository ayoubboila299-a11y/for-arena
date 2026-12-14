local txd
local imported = false
addEventHandler("onClientResourceStart", resourceRoot, function()
    txd = engineLoadTXD("txd/swat.txd")
    if not txd then
        outputDebugString("special_forces_285: failed to load TXD", 1)
        return
    end
    imported = engineImportTXD(txd, 285)
    if not imported then
        outputDebugString("special_forces_285: failed to import TXD for 285", 1)
        destroyElement(txd)
        txd = nil
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    if imported then engineRestoreModel(285) end
    if isElement(txd) then destroyElement(txd) end
end)
